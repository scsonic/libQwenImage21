#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
#include <MNN/expr/Expr.hpp>
#include <MNN/expr/ExprCreator.hpp>
#include <llm/llm.hpp>

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <te_config.json> <prompts.txt> <out.bin>\n", argv[0]);
        return 1;
    }
    std::string cfg = argv[1];
    std::string promptsFile = argv[2];
    std::string outPath = argv[3];

    std::vector<std::string> prompts;
    {
        std::ifstream pf(promptsFile);
        std::string line;
        while (std::getline(pf, line)) {
            if (!line.empty()) prompts.push_back(line);
        }
    }
    if (prompts.empty()) { fprintf(stderr, "No prompts\n"); return 1; }

    std::shared_ptr<MNN::Transformer::Llm> te(MNN::Transformer::Llm::createLLM(cfg), MNN::Transformer::Llm::destroy);
    if (!te) { fprintf(stderr, "createLLM failed\n"); return 1; }
    te->set_config("{\"backend_type\":\"cpu\",\"thread_num\":4}");
    if (!te->load()) { fprintf(stderr, "load failed\n"); return 1; }

    constexpr int kDropIdx = 14;
    const char* kSysPrompt = "Comprehend and analyze the provided prompt.";
    const char* kTeOut = "/Add_182_output_0";

    std::vector<float> all;
    uint32_t totalTokens = 0;
    uint32_t hiddenDim = 0;

    for (size_t pi = 0; pi < prompts.size(); ++pi) {
        std::string full = std::string("<|im_start|>system\n") + kSysPrompt + "<|im_end|>\n<|im_start|>user\n" +
                           prompts[pi] + "<|im_end|>\n<|im_start|>assistant\n";
        auto ids = te->tokenizer_encode(full);
        if ((int)ids.size() <= kDropIdx || te->forward(ids) == nullptr) {
            fprintf(stderr, "forward failed on prompt %zu\n", pi);
            return 1;
        }
        auto outs = te->getOutputs();
        int idx = te->getOutputIndex(kTeOut);
        if (idx < 0 || idx >= (int)outs.size()) {
            fprintf(stderr, "missing output %s\n", kTeOut);
            return 1;
        }
        auto h = MNN::Express::_Convert(outs[idx], MNN::Express::NCHW);
        auto info = h->getInfo();
        int T = info->dim[1];
        int D = info->dim[2];
        int L = T - kDropIdx;
        if (hiddenDim == 0) hiddenDim = (uint32_t)D;
        const float* p = h->readMap<float>() + (size_t)kDropIdx * D;
        size_t oldSz = all.size();
        all.resize(oldSz + (size_t)L * D);
        memcpy(all.data() + oldSz, p, (size_t)L * D * sizeof(float));
        totalTokens += (uint32_t)L;
        outs.clear();
        te->reset();
        if ((pi + 1) % 20 == 0 || pi + 1 == prompts.size()) {
            printf("  encoded %zu/%zu prompts (%u tokens, dim=%u)\n", pi + 1, prompts.size(), totalTokens, hiddenDim);
            fflush(stdout);
        }
    }

    std::ofstream out(outPath, std::ios::binary);
    out.write(reinterpret_cast<const char*>(&totalTokens), 4);
    out.write(reinterpret_cast<const char*>(&hiddenDim), 4);
    out.write(reinterpret_cast<const char*>(all.data()), all.size() * sizeof(float));
    printf("Saved %s: [%u, %u] fp32\n", outPath.c_str(), totalTokens, hiddenDim);
    return 0;
}
