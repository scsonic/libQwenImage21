package com.scsonic.qwenimage21.demo;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.ClipData;
import android.content.ContentValues;
import android.content.Intent;
import android.content.SharedPreferences;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Color;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.os.StatFs;
import android.provider.MediaStore;
import android.view.Gravity;
import android.view.View;
import android.widget.AdapterView;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.RadioButton;
import android.widget.RadioGroup;
import android.widget.Spinner;
import android.widget.TextView;
import android.widget.Toast;

import com.scsonic.qwenimage21.ModelDownloader;
import com.scsonic.qwenimage21.QwenImage21;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.Random;

/**
 * Redesigned 4-tab English Demo App for Qwen-Image-2.1 DMD2 2-step OpenCL Layer Streaming:
 *   1. About & Models  (DMD2 HF + GitHub links, auto file check, sizes, live download %)
 *   2. Text -> Image   (Presets 256..1080p + Custom x32, semi-transparent blocker if models missing)
 *   3. Image -> Image  (Multi-select up to 5 reference images, presets + Custom x32, blocker if missing)
 *   4. Queue           (Persistent history: Running / Queued / Done + elapsed time / Error + Retry w/ Random Seed, Pause/Resume)
 */
public final class MainActivity extends Activity {
    private static final String URL_QWEN_HF = "https://huggingface.co/Qwen/Qwen-Image-2.1";
    private static final String URL_DMD2_HF = "https://huggingface.co/linoyts/Qwen-Image-2.1-DMD2-2steps";
    private static final String URL_ASFT_HF = "https://huggingface.co/evankuo/ASFT";
    private static final String URL_GITHUB = "https://github.com/scsonic/libQwenImage21";
    private static final int REQ_PICK_REFS = 1001;
    private static final int REQ_SAVE_IMAGE = 1002;
    private static final int MAX_REFS = 5;
    private String pendingSaveSourcePath;

    private static final class SizePreset {
        final String label;
        final int w, h;
        final boolean custom;
        SizePreset(String label, int w, int h, boolean custom) {
            this.label = label; this.w = w; this.h = h; this.custom = custom;
        }
        @Override public String toString() { return label; }
    }

    private static final SizePreset[] PRESETS = {
        new SizePreset("256×256  (1:1 · ~42 s)", 256, 256, false),
        new SizePreset("320×320  (1:1 · ~45 s)", 320, 320, false),
        new SizePreset("384×384  (1:1 · ~70 s)", 384, 384, false),
        new SizePreset("512×512  (1:1 · ~105 s)", 512, 512, false),
        new SizePreset("640×480  (4:3 · ~121 s)", 640, 480, false),
        new SizePreset("480×640  (3:4 · ~122 s)", 480, 640, false),
        new SizePreset("800×448  (16:9 · ~143 s)", 800, 448, false),
        new SizePreset("960×544  (16:9 qHD · ~215 s)", 960, 544, false),
        new SizePreset("1024×1024  (1:1 1 MP · ~8.8 m)", 1024, 1024, false),
        new SizePreset("1280×736  (16:9 720p · ~7.6 m)", 1280, 736, false),
        new SizePreset("1920×1088  (16:9 1080p · ~25.6 m)", 1920, 1088, false),
        new SizePreset("Custom (multiple of 32)", 512, 512, true),
    };

    private static final class ModelSpec {
        final String path;
        final String repo;
        final String remotePath;
        final String label;
        final long expectedBytes;
        final boolean forEditOnly;
        ModelSpec(String path, String label, long expectedBytes, boolean forEditOnly) {
            this(path, ModelDownloader.DEFAULT_REPO, path, label, expectedBytes, forEditOnly);
        }
        ModelSpec(String path, String repo, String remotePath, String label, long expectedBytes, boolean forEditOnly) {
            this.path = path; this.repo = repo; this.remotePath = remotePath;
            this.label = label; this.expectedBytes = expectedBytes; this.forEditOnly = forEditOnly;
        }
    }

    private static final ModelSpec[] SPECS_SHARED = {
        new ModelSpec("vae_decoder_tiny.mnn", "Tiny VAE Decoder (TAEQI2.1)", 15_314_004L, false),
        new ModelSpec("vae_encoder_tiny.mnn", "Tiny VAE Encoder (TAEQI2.1)", 15_314_132L, false),
    };

    private static final ModelSpec[] SPECS_DIT_Q4 = {
        new ModelSpec("qwen-image-2.1-dmd2-2step-q4.asft", ModelDownloader.ASFT_REPO,
                "qwen-image-2.1/qwen-image-2.1-dmd2-2step-q4.asft",
                "DiT DMD2 2-Step · 4-bit Q4 (.asft)", 4_700_917_760L, false),
    };

    private static final ModelSpec[] SPECS_DIT_Q8 = {
        new ModelSpec("qwen-image-2.1-dmd2-2step-q8.asft", ModelDownloader.ASFT_REPO,
                "qwen-image-2.1/qwen-image-2.1-dmd2-2step-q8.asft",
                "DiT DMD2 2-Step · 8-bit Q8 (.asft)", 8_190_578_688L, false),
    };

    private static final ModelSpec[] SPECS_DIT_4STEP = {
        new ModelSpec("qwen-image-2.1-uc-lightning-4step-q4.asft", ModelDownloader.ASFT_REPO,
                "qwen-image-2.1/qwen-image-2.1-uc-lightning-4step-q4.asft",
                "DiT UC Lightning 4-Step · 4-bit Q4 (.asft)", 4_667_363_328L, false),
    };

    private static final ModelSpec[] SPECS_TE_8B = {
        new ModelSpec("text_encoder/llm.mnn.weight", "Qwen3-VL-8B Weights", 4_732_532_162L, false),
        new ModelSpec("text_encoder/embeddings_int4.bin", "Qwen3-VL-8B Embeddings", 388_956_160L, false),
        new ModelSpec("text_encoder/llm.mnn", "Qwen3-VL-8B Graph", 591_728L, false),
        new ModelSpec("text_encoder/tokenizer.txt", "Qwen3-VL-8B Tokenizer", 3_193_555L, false),
        new ModelSpec("text_encoder/llm_config.json", "Qwen3-VL-8B LLM Config", 6_436L, false),
        new ModelSpec("text_encoder/te_config.json", "Qwen3-VL-8B TE Config", 253L, false),
        new ModelSpec("text_encoder/te_llm_config.json", "Qwen3-VL-8B TE LLM Config", 6_426L, false),
        new ModelSpec("text_encoder/visual.mnn.weight", "Qwen3-VL-8B Vision Weights (I2I)", 326_728_744L, true),
        new ModelSpec("text_encoder/visual.mnn", "Qwen3-VL-8B Vision Graph (I2I)", 562_048L, true),
        new ModelSpec("text_encoder/te_vl_config.json", "Qwen3-VL-8B VL Config (I2I)", 400L, true),
        new ModelSpec("text_encoder/te_vl_llm_config.json", "Qwen3-VL-8B VL LLM Config (I2I)", 6_386L, true),
    };

    private static final ModelSpec[] SPECS_TE_4B = {
        new ModelSpec("text_encoder_4b/llm.mnn.weight", "Qwen3-VL-4B Weights", 2_709_972_658L, false),
        new ModelSpec("text_encoder_4b/llm.mnn", "Qwen3-VL-4B Graph", 591_728L, false),
        new ModelSpec("text_encoder_4b/tokenizer.txt", "Qwen3-VL-4B Tokenizer", 3_193_555L, false),
        new ModelSpec("text_encoder_4b/llm_config.json", "Qwen3-VL-4B LLM Config", 6_446L, false),
        new ModelSpec("text_encoder_4b/te_config.json", "Qwen3-VL-4B TE Config", 253L, false),
        new ModelSpec("text_encoder_4b/te_llm_config.json", "Qwen3-VL-4B TE LLM Config", 6_436L, false),
        new ModelSpec("text_encoder_4b/proj_4b_to_8b.bin", "4B → 8B Output Projector (2560→4096)", 20_987_920L, false),
        new ModelSpec("text_encoder_4b/visual.mnn.weight", "Qwen3-VL-4B Vision Weights (I2I)", 242_953_564L, true),
        new ModelSpec("text_encoder_4b/visual.mnn", "Qwen3-VL-4B Vision Graph (I2I)", 502_512L, true),
        new ModelSpec("text_encoder_4b/te_vl_config.json", "Qwen3-VL-4B VL Config (I2I)", 400L, true),
        new ModelSpec("text_encoder_4b/te_vl_llm_config.json", "Qwen3-VL-4B VL LLM Config (I2I)", 6_396L, true),
    };

    private SharedPreferences prefs;
    private int backendMode = QwenImage21.BACKEND_AUTO;
    private boolean useDitQ8 = false;
    private boolean useDit4Step = false;
    private boolean useTextEncoder4B = false;
    private boolean useLiteCa = false;
    private boolean syncingLiteCa = false;

    private File modelDir;
    private File refCacheDir;
    private JobQueueManager queue;
    private final Random rng = new Random();
    private final List<String> selectedRefPaths = new ArrayList<>();

    private View pageAbout, pageT2I, pageI2I, pageQueue;
    private Button navAbout, navT2I, navI2I, navQueue;
    private TextView headerStatus;

    // Tab 1: Models & Settings
    private TextView modelsSummary, deviceInfo, dlFileLabel, dlPercentLabel, benchResult, envDetectInfo;
    private Button btnDownloadModels, btnRunBenchmark;
    private RadioGroup rgBackend, rgTextEncoder, rgDitQuant;
    private RadioButton rbAuto, rbCpu, rbOpencl, rbVulkan, rbNpu, rbTe8b, rbTe4b, rbDitQ4, rbDitQ8, rbDit4Step;
    private CheckBox cbLiteCa, t2iCbLiteCa, i2iCbLiteCa;
    private View dlProgressBox;
    private ProgressBar dlProgressBar;
    private LinearLayout modelFileList;
    private ModelDownloader downloader;
    private boolean downloading = false;
    private boolean benchmarking = false;

    // Tab 2: T2I
    private EditText t2iPrompt, t2iSeed, t2iCustomW, t2iCustomH;
    private Spinner t2iSizeSpinner;
    private View t2iCustomRow, t2iBlocker, t2iLastResultCard;
    private TextView t2iLastResultMeta;
    private ImageView t2iLastResultImg;

    // Tab 3: I2I
    private EditText i2iPrompt, i2iSeed, i2iCustomW, i2iCustomH;
    private Spinner i2iSizeSpinner;
    private View i2iCustomRow, i2iBlocker, i2iLastResultCard;
    private TextView i2iRefLabel, i2iLastResultMeta;
    private ImageView i2iLastResultImg;
    private LinearLayout i2iRefStrip;

    // Tab 4: Queue
    private TextView queueSummary;
    private Button btnQueuePauseResume;
    private LinearLayout queueList;

    private int currentTab = 0;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        File base = getExternalFilesDir(null);
        if (base == null) base = getFilesDir();
        modelDir = new File(base, "qwen_image21");
        modelDir.mkdirs();
        refCacheDir = new File(base, "refs");
        refCacheDir.mkdirs();

        prefs = getSharedPreferences("qi21_settings", MODE_PRIVATE);
        backendMode = prefs.getInt("backend_mode", QwenImage21.BACKEND_AUTO);
        useDitQ8 = prefs.getBoolean("use_dit_q8", false);
        useDit4Step = prefs.getBoolean("use_dit_4step", true);
        useTextEncoder4B = prefs.getBoolean("use_te_4b", false);
        useLiteCa = prefs.getBoolean("use_liteca", true);

        queue = new JobQueueManager(this, modelDir);
        queue.setStreamingConfig(backendMode, useDitQ8, useTextEncoder4B, useDit4Step, useLiteCa);
        queue.setListener(this::refreshQueueUI);

        bindViews();
        setupAboutTab();
        setupT2ITab();
        setupI2ITab();
        setupQueueTab();
        setupNavigation();

        refreshModelStatus();
        refreshQueueUI();
        switchTab(0);
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (downloader != null) downloader.cancel();
        if (queue != null) queue.shutdown();
    }

    private void bindViews() {
        headerStatus = findViewById(R.id.header_status);
        pageAbout = findViewById(R.id.page_about);
        pageT2I = findViewById(R.id.page_t2i);
        pageI2I = findViewById(R.id.page_i2i);
        pageQueue = findViewById(R.id.page_queue);

        navAbout = findViewById(R.id.nav_about);
        navT2I = findViewById(R.id.nav_t2i);
        navI2I = findViewById(R.id.nav_i2i);
        navQueue = findViewById(R.id.nav_queue);

        modelsSummary = findViewById(R.id.models_summary);
        deviceInfo = findViewById(R.id.device_info);
        btnDownloadModels = findViewById(R.id.btn_download_models);
        btnRunBenchmark = findViewById(R.id.btn_run_benchmark);
        benchResult = findViewById(R.id.bench_result);
        envDetectInfo = findViewById(R.id.env_detect_info);
        rgBackend = findViewById(R.id.rg_backend);
        rbAuto = findViewById(R.id.rb_auto);
        rbCpu = findViewById(R.id.rb_cpu);
        rbOpencl = findViewById(R.id.rb_opencl);
        rbVulkan = findViewById(R.id.rb_vulkan);
        rbNpu = findViewById(R.id.rb_npu);
        rgTextEncoder = findViewById(R.id.rg_text_encoder);
        rbTe8b = findViewById(R.id.rb_te_8b);
        rbTe4b = findViewById(R.id.rb_te_4b);
        rgDitQuant = findViewById(R.id.rg_dit_quant);
        rbDitQ4 = findViewById(R.id.rb_dit_q4);
        rbDitQ8 = findViewById(R.id.rb_dit_q8);
        rbDit4Step = findViewById(R.id.rb_dit_4step);
        cbLiteCa = findViewById(R.id.cb_liteca);
        t2iCbLiteCa = findViewById(R.id.t2i_cb_liteca);
        i2iCbLiteCa = findViewById(R.id.i2i_cb_liteca);
        dlProgressBox = findViewById(R.id.dl_progress_box);
        dlFileLabel = findViewById(R.id.dl_file_label);
        dlPercentLabel = findViewById(R.id.dl_percent_label);
        dlProgressBar = findViewById(R.id.dl_progress_bar);
        modelFileList = findViewById(R.id.model_file_list);

        t2iPrompt = findViewById(R.id.t2i_prompt);
        t2iSeed = findViewById(R.id.t2i_seed);
        t2iSizeSpinner = findViewById(R.id.t2i_size_spinner);
        t2iCustomRow = findViewById(R.id.t2i_custom_size_row);
        t2iCustomW = findViewById(R.id.t2i_custom_w);
        t2iCustomH = findViewById(R.id.t2i_custom_h);
        t2iBlocker = findViewById(R.id.t2i_blocker);
        t2iLastResultCard = findViewById(R.id.t2i_last_result_card);
        t2iLastResultMeta = findViewById(R.id.t2i_last_result_meta);
        t2iLastResultImg = findViewById(R.id.t2i_last_result_img);

        i2iPrompt = findViewById(R.id.i2i_prompt);
        i2iSeed = findViewById(R.id.i2i_seed);
        i2iSizeSpinner = findViewById(R.id.i2i_size_spinner);
        i2iCustomRow = findViewById(R.id.i2i_custom_size_row);
        i2iCustomW = findViewById(R.id.i2i_custom_w);
        i2iCustomH = findViewById(R.id.i2i_custom_h);
        i2iBlocker = findViewById(R.id.i2i_blocker);
        i2iRefLabel = findViewById(R.id.i2i_ref_label);
        i2iRefStrip = findViewById(R.id.i2i_ref_strip);
        i2iLastResultCard = findViewById(R.id.i2i_last_result_card);
        i2iLastResultMeta = findViewById(R.id.i2i_last_result_meta);
        i2iLastResultImg = findViewById(R.id.i2i_last_result_img);

        findViewById(R.id.btn_t2i_clear_result).setOnClickListener(v -> t2iLastResultCard.setVisibility(View.GONE));
        findViewById(R.id.btn_i2i_clear_result).setOnClickListener(v -> i2iLastResultCard.setVisibility(View.GONE));

        queueSummary = findViewById(R.id.queue_summary);
        btnQueuePauseResume = findViewById(R.id.btn_queue_pause_resume);
        queueList = findViewById(R.id.queue_list);
    }

    private void setupNavigation() {
        navAbout.setOnClickListener(v -> switchTab(0));
        navT2I.setOnClickListener(v -> switchTab(1));
        navI2I.setOnClickListener(v -> switchTab(2));
        navQueue.setOnClickListener(v -> switchTab(3));
        findViewById(R.id.btn_t2i_goto_models).setOnClickListener(v -> switchTab(0));
        findViewById(R.id.btn_i2i_goto_models).setOnClickListener(v -> switchTab(0));
    }

    private void switchTab(int idx) {
        currentTab = idx;
        pageAbout.setVisibility(idx == 0 ? View.VISIBLE : View.GONE);
        pageT2I.setVisibility(idx == 1 ? View.VISIBLE : View.GONE);
        pageI2I.setVisibility(idx == 2 ? View.VISIBLE : View.GONE);
        pageQueue.setVisibility(idx == 3 ? View.VISIBLE : View.GONE);

        Button[] tabs = {navAbout, navT2I, navI2I, navQueue};
        for (int i = 0; i < tabs.length; i++) {
            tabs[i].setTextColor(i == idx ? Color.parseColor("#2563EB") : Color.parseColor("#6B7280"));
            tabs[i].setBackgroundColor(i == idx ? Color.parseColor("#EFF6FF") : Color.TRANSPARENT);
        }
        if (idx == 0) refreshModelStatus();
        if (idx == 3) refreshQueueUI();
    }

    // ------------------------------------------------------------------ TAB 1: About & Models

    private void setupAboutTab() {
        findViewById(R.id.btn_link_qwen_hf).setOnClickListener(v -> openUrl(URL_QWEN_HF));
        findViewById(R.id.btn_link_hf).setOnClickListener(v -> openUrl(URL_DMD2_HF));
        findViewById(R.id.btn_link_asft_hf).setOnClickListener(v -> openUrl(URL_ASFT_HF));
        findViewById(R.id.btn_link_github).setOnClickListener(v -> openUrl(URL_GITHUB));
        findViewById(R.id.btn_refresh_models).setOnClickListener(v -> {
            refreshModelStatus();
            Toast.makeText(this, "Model status refreshed", Toast.LENGTH_SHORT).show();
        });
        btnDownloadModels.setOnClickListener(v -> {
            if (downloading) {
                if (downloader != null) downloader.cancel();
            } else {
                startModelDownload();
            }
        });

        rbAuto.setChecked(backendMode == QwenImage21.BACKEND_AUTO);
        rbCpu.setChecked(backendMode == QwenImage21.BACKEND_CPU);
        rbOpencl.setChecked(backendMode == QwenImage21.BACKEND_OPENCL);
        rbVulkan.setChecked(backendMode == QwenImage21.BACKEND_VULKAN);
        rbNpu.setChecked(backendMode == QwenImage21.BACKEND_NPU);
        rbTe4b.setChecked(useTextEncoder4B);
        rbTe8b.setChecked(!useTextEncoder4B);
        rbDit4Step.setChecked(useDit4Step);
        rbDitQ8.setChecked(!useDit4Step && useDitQ8);
        rbDitQ4.setChecked(!useDit4Step && !useDitQ8);
        syncLiteCaCheckboxes(useLiteCa);

        CheckBox.OnCheckedChangeListener liteCaListener = (btn, isChecked) -> {
            if (syncingLiteCa) return;
            useLiteCa = isChecked;
            prefs.edit().putBoolean("use_liteca", useLiteCa).apply();
            syncLiteCaCheckboxes(useLiteCa);
            queue.setStreamingConfig(backendMode, useDitQ8, useTextEncoder4B, useDit4Step, useLiteCa);
        };
        cbLiteCa.setOnCheckedChangeListener(liteCaListener);
        t2iCbLiteCa.setOnCheckedChangeListener(liteCaListener);
        i2iCbLiteCa.setOnCheckedChangeListener(liteCaListener);

        new Thread(() -> {
            String envTxt;
            try { envTxt = QwenImage21.detectEnvironment(modelDir); }
            catch (Throwable t) { envTxt = "Env detect error: " + t.getMessage(); }
            String finalEnv = envTxt;
            runOnUiThread(() -> envDetectInfo.setText(finalEnv));
        }, "Qi21EnvDetect").start();

        rgBackend.setOnCheckedChangeListener((g, id) -> {
            if (id == R.id.rb_cpu) backendMode = QwenImage21.BACKEND_CPU;
            else if (id == R.id.rb_opencl) backendMode = QwenImage21.BACKEND_OPENCL;
            else if (id == R.id.rb_vulkan) backendMode = QwenImage21.BACKEND_VULKAN;
            else if (id == R.id.rb_npu) backendMode = QwenImage21.BACKEND_NPU;
            else backendMode = QwenImage21.BACKEND_AUTO;
            prefs.edit().putInt("backend_mode", backendMode).apply();
            queue.setStreamingConfig(backendMode, useDitQ8, useTextEncoder4B, useDit4Step, useLiteCa);
        });
        rgTextEncoder.setOnCheckedChangeListener((g, id) -> {
            useTextEncoder4B = (id == R.id.rb_te_4b);
            prefs.edit().putBoolean("use_te_4b", useTextEncoder4B).apply();
            queue.setStreamingConfig(backendMode, useDitQ8, useTextEncoder4B, useDit4Step, useLiteCa);
            refreshModelStatus();
        });
        rgDitQuant.setOnCheckedChangeListener((g, id) -> {
            useDit4Step = (id == R.id.rb_dit_4step);
            useDitQ8 = (id == R.id.rb_dit_q8);
            prefs.edit().putBoolean("use_dit_4step", useDit4Step).putBoolean("use_dit_q8", useDitQ8).apply();
            queue.setStreamingConfig(backendMode, useDitQ8, useTextEncoder4B, useDit4Step, useLiteCa);
            refreshModelStatus();
        });

        btnRunBenchmark.setOnClickListener(v -> {
            if (benchmarking) return;
            benchmarking = true;
            btnRunBenchmark.setEnabled(false);
            btnRunBenchmark.setText("Running 4-Backend GEMM Benchmark...");
            benchResult.setText("Running W4A16 GEMM (256×4096×4096) on CPU / OpenCL / Vulkan / Qualcomm NPU...\nPlease wait ~3-5 seconds.");
            new Thread(() -> {
                String out;
                try {
                    out = QwenImage21.benchmarkGemm(modelDir);
                } catch (Throwable t) {
                    out = "Benchmark error: " + t.getMessage();
                }
                String finalOut = out;
                runOnUiThread(() -> {
                    benchmarking = false;
                    btnRunBenchmark.setEnabled(true);
                    btnRunBenchmark.setText("Run GEMM Benchmark (CPU / OpenCL / NPU / Vulkan)");
                    benchResult.setText(finalOut);
                });
            }, "Qi21Bench").start();
        });
    }

    private void syncLiteCaCheckboxes(boolean checked) {
        syncingLiteCa = true;
        if (cbLiteCa != null) cbLiteCa.setChecked(checked);
        if (t2iCbLiteCa != null) t2iCbLiteCa.setChecked(checked);
        if (i2iCbLiteCa != null) i2iCbLiteCa.setChecked(checked);
        syncingLiteCa = false;
    }

    private List<ModelSpec> activeModelSpecs() {
        List<ModelSpec> list = new ArrayList<>();
        ModelSpec[] ditSpecs = useDit4Step ? SPECS_DIT_4STEP : (useDitQ8 ? SPECS_DIT_Q8 : SPECS_DIT_Q4);
        java.util.Collections.addAll(list, ditSpecs);
        java.util.Collections.addAll(list, useTextEncoder4B ? SPECS_TE_4B : SPECS_TE_8B);
        java.util.Collections.addAll(list, SPECS_SHARED);
        return list;
    }

    private void openUrl(String url) {
        try {
            startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(url)));
        } catch (Exception e) {
            Toast.makeText(this, "Cannot open link: " + url, Toast.LENGTH_SHORT).show();
        }
    }

    private boolean hasAllT2IModels() {
        for (ModelSpec s : activeModelSpecs()) {
            if (!s.forEditOnly && !new File(modelDir, s.path).isFile()) return false;
        }
        return true;
    }

    private boolean hasAllI2IModels() {
        for (ModelSpec s : activeModelSpecs()) {
            if (!new File(modelDir, s.path).isFile()) return false;
        }
        return true;
    }

    private void refreshModelStatus() {
        List<ModelSpec> specs = activeModelSpecs();
        int present = 0;
        long bytesOnDisk = 0;
        long totalExpected = 0;
        modelFileList.removeAllViews();

        for (ModelSpec s : specs) {
            File f = new File(modelDir, s.path);
            boolean ok = f.isFile() && f.length() > 0;
            if (ok) {
                present++;
                bytesOnDisk += f.length();
            }
            totalExpected += s.expectedBytes;

            LinearLayout row = new LinearLayout(this);
            row.setOrientation(LinearLayout.HORIZONTAL);
            row.setGravity(Gravity.CENTER_VERTICAL);
            row.setPadding(8, 14, 8, 14);
            row.setBackgroundColor(Color.WHITE);

            LinearLayout left = new LinearLayout(this);
            left.setOrientation(LinearLayout.VERTICAL);
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
            left.setLayoutParams(lp);

            TextView title = new TextView(this);
            title.setText(s.label);
            title.setTextColor(Color.parseColor("#111827"));
            title.setTextSize(13f);

            TextView sub = new TextView(this);
            sub.setText(s.path + " · " + formatSize(ok ? f.length() : s.expectedBytes));
            sub.setTextColor(Color.parseColor("#6B7280"));
            sub.setTextSize(11f);

            left.addView(title);
            left.addView(sub);

            TextView badge = new TextView(this);
            badge.setText(ok ? "READY" : "MISSING");
            badge.setTextSize(11f);
            badge.setPadding(14, 5, 14, 5);
            badge.setTextColor(ok ? Color.parseColor("#065F46") : Color.parseColor("#991B1B"));
            badge.setBackgroundColor(ok ? Color.parseColor("#D1FAE5") : Color.parseColor("#FEE2E2"));

            row.addView(left);
            row.addView(badge);
            row.setOnClickListener(v -> new AlertDialog.Builder(this)
                    .setTitle(s.label)
                    .setMessage("Relative path: " + s.path
                            + "\nFull path: " + f.getAbsolutePath()
                            + "\nStatus: " + (ok ? "Present on device" : "Missing")
                            + "\nSize: " + formatSize(ok ? f.length() : s.expectedBytes))
                    .setPositiveButton("OK", null)
                    .show());

            modelFileList.addView(row);
            View div = new View(this);
            div.setLayoutParams(new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 1));
            div.setBackgroundColor(Color.parseColor("#F3F4F6"));
            modelFileList.addView(div);
        }

        boolean t2iReady = hasAllT2IModels();
        boolean i2iReady = hasAllI2IModels();
        modelsSummary.setText(present + " / " + specs.size() + " ready (" + formatSize(bytesOnDisk) + ")");
        modelsSummary.setTextColor(i2iReady ? Color.parseColor("#059669") : Color.parseColor("#D97706"));

        int freeRamMb = QwenImage21.availableMemoryMB();
        long freeStorage = 0;
        try {
            StatFs sf = new StatFs(modelDir.getAbsolutePath());
            freeStorage = sf.getAvailableBytes();
        } catch (Exception ignored) {}
        deviceInfo.setText(String.format(Locale.US, "Free RAM: %d MB · Free Storage: %s · Total Package: %s",
                freeRamMb, formatSize(freeStorage), formatSize(totalExpected)));

        headerStatus.setText(i2iReady ? "Models Ready" : (t2iReady ? "T2I Ready" : "Models Missing"));
        headerStatus.setTextColor(i2iReady ? Color.parseColor("#34D399") : Color.parseColor("#FBBF24"));

        btnDownloadModels.setText(downloading ? "Cancel Download" : (i2iReady ? "Verify / Re-download" : "Download Missing Models"));
        t2iBlocker.setVisibility(t2iReady ? View.GONE : View.VISIBLE);
        i2iBlocker.setVisibility(i2iReady ? View.GONE : View.VISIBLE);
    }

    private void startModelDownload() {
        List<ModelSpec> missingSpecs = new ArrayList<>();
        for (ModelSpec s : activeModelSpecs()) {
            if (!new File(modelDir, s.path).isFile()) missingSpecs.add(s);
        }
        if (missingSpecs.isEmpty()) {
            Toast.makeText(this, "All model files are already present!", Toast.LENGTH_SHORT).show();
            return;
        }
        downloading = true;
        dlProgressBox.setVisibility(View.VISIBLE);
        dlProgressBar.setProgress(0);
        dlPercentLabel.setText("0%");
        dlFileLabel.setText("Connecting to Hugging Face...");
        btnDownloadModels.setText("Cancel Download");

        new Thread(() -> {
            String err = null;
            try {
                // Group missing specs by Hugging Face repository (evankuo/ASFT vs evankuo/Qwen-Image-2.1-MNN)
                java.util.LinkedHashMap<String, List<ModelSpec>> byRepo = new java.util.LinkedHashMap<>();
                for (ModelSpec s : missingSpecs) {
                    List<ModelSpec> grp = byRepo.get(s.repo);
                    if (grp == null) {
                        grp = new ArrayList<>();
                        byRepo.put(s.repo, grp);
                    }
                    grp.add(s);
                }
                for (java.util.Map.Entry<String, List<ModelSpec>> entry : byRepo.entrySet()) {
                    List<ModelSpec> grp = entry.getValue();
                    String[] remotes = new String[grp.size()];
                    String[] locals = new String[grp.size()];
                    for (int i = 0; i < grp.size(); i++) {
                        remotes[i] = grp.get(i).remotePath;
                        locals[i] = grp.get(i).path;
                    }
                    downloader = new ModelDownloader(entry.getKey(), "main");
                    downloader.downloadMappedFiles(modelDir, remotes, locals, (file, done, total) -> {
                        int pct = total > 0 ? (int) Math.min(100, (done * 100L) / total) : 0;
                        runOnUiThread(() -> {
                            dlProgressBar.setProgress(pct);
                            dlPercentLabel.setText(pct + "%");
                            dlFileLabel.setText(file + " (" + formatSize(done) + " / " + formatSize(total) + ")");
                        });
                    });
                }
            } catch (Exception e) {
                err = e.getMessage() != null ? e.getMessage() : e.getClass().getSimpleName();
            }
            String finalErr = err;
            runOnUiThread(() -> {
                downloading = false;
                dlProgressBox.setVisibility(View.GONE);
                refreshModelStatus();
                if (finalErr != null) {
                    new AlertDialog.Builder(this)
                            .setTitle("Download Note")
                            .setMessage(finalErr + "\n\nYou can also push .asft files via adb into:\n"
                                    + modelDir.getAbsolutePath())
                            .setPositiveButton("OK", null)
                            .show();
                } else {
                    Toast.makeText(this, "Download complete!", Toast.LENGTH_LONG).show();
                }
            });
        }, "Qi21Download").start();
    }

    // ------------------------------------------------------------------ TAB 2: Text -> Image

    private void setupT2ITab() {
        ArrayAdapter<SizePreset> adapter = new ArrayAdapter<>(this, android.R.layout.simple_spinner_dropdown_item, PRESETS);
        t2iSizeSpinner.setAdapter(adapter);
        t2iSizeSpinner.setSelection(1);  // Default 320x320 (~45s)
        t2iSizeSpinner.setOnItemSelectedListener(new AdapterView.OnItemSelectedListener() {
            @Override public void onItemSelected(AdapterView<?> p, View v, int pos, long id) {
                t2iCustomRow.setVisibility(PRESETS[pos].custom ? View.VISIBLE : View.GONE);
            }
            @Override public void onNothingSelected(AdapterView<?> p) {}
        });

        findViewById(R.id.t2i_rand_seed).setOnClickListener(v ->
                t2iSeed.setText(String.valueOf(1 + rng.nextInt(999_999))));

        findViewById(R.id.btn_t2i_enqueue).setOnClickListener(v -> {
            String prompt = t2iPrompt.getText().toString().trim();
            if (prompt.isEmpty()) {
                Toast.makeText(this, "Please enter a prompt", Toast.LENGTH_SHORT).show();
                return;
            }
            int[] wh = resolveSize(t2iSizeSpinner, t2iCustomW, t2iCustomH);
            int seed = parseIntOr(t2iSeed.getText().toString(), 42);
            queue.enqueue(JobQueueManager.Mode.T2I, prompt, null, wh[0], wh[1], seed);
            Toast.makeText(this, "Added " + wh[0] + "×" + wh[1] + " job to Queue", Toast.LENGTH_SHORT).show();
            switchTab(3);
        });
    }

    // ------------------------------------------------------------------ TAB 3: Image -> Image

    private void setupI2ITab() {
        ArrayAdapter<SizePreset> adapter = new ArrayAdapter<>(this, android.R.layout.simple_spinner_dropdown_item, PRESETS);
        i2iSizeSpinner.setAdapter(adapter);
        i2iSizeSpinner.setSelection(2);  // Default 384x384
        i2iSizeSpinner.setOnItemSelectedListener(new AdapterView.OnItemSelectedListener() {
            @Override public void onItemSelected(AdapterView<?> p, View v, int pos, long id) {
                i2iCustomRow.setVisibility(PRESETS[pos].custom ? View.VISIBLE : View.GONE);
            }
            @Override public void onNothingSelected(AdapterView<?> p) {}
        });

        findViewById(R.id.i2i_rand_seed).setOnClickListener(v ->
                i2iSeed.setText(String.valueOf(1 + rng.nextInt(999_999))));

        findViewById(R.id.btn_i2i_pick).setOnClickListener(v -> {
            if (selectedRefPaths.size() >= MAX_REFS) {
                Toast.makeText(this, "Maximum " + MAX_REFS + " reference images allowed", Toast.LENGTH_SHORT).show();
                return;
            }
            Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            intent.addCategory(Intent.CATEGORY_OPENABLE);
            intent.setType("image/*");
            intent.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
            startActivityForResult(intent, REQ_PICK_REFS);
        });

        findViewById(R.id.btn_i2i_clear_refs).setOnClickListener(v -> {
            selectedRefPaths.clear();
            refreshRefStrip();
        });

        findViewById(R.id.btn_i2i_enqueue).setOnClickListener(v -> {
            if (selectedRefPaths.isEmpty()) {
                Toast.makeText(this, "Please select 1 to " + MAX_REFS + " reference images", Toast.LENGTH_SHORT).show();
                return;
            }
            String prompt = i2iPrompt.getText().toString().trim();
            if (prompt.isEmpty()) {
                Toast.makeText(this, "Please enter an edit instruction", Toast.LENGTH_SHORT).show();
                return;
            }
            int[] wh = resolveSize(i2iSizeSpinner, i2iCustomW, i2iCustomH);
            int seed = parseIntOr(i2iSeed.getText().toString(), 42);
            queue.enqueue(JobQueueManager.Mode.I2I, prompt, new ArrayList<>(selectedRefPaths), wh[0], wh[1], seed);
            Toast.makeText(this, "Added Edit job (" + selectedRefPaths.size() + " ref) to Queue", Toast.LENGTH_SHORT).show();
            switchTab(3);
        });
        refreshRefStrip();
    }

    @Override
    protected void onActivityResult(int req, int res, Intent data) {
        super.onActivityResult(req, res, data);
        if (req == REQ_PICK_REFS && res == RESULT_OK && data != null) {
            ClipData clip = data.getClipData();
            if (clip != null) {
                for (int i = 0; i < clip.getItemCount() && selectedRefPaths.size() < MAX_REFS; i++) {
                    String p = copyUriToCache(clip.getItemAt(i).getUri());
                    if (p != null) selectedRefPaths.add(p);
                }
            } else if (data.getData() != null && selectedRefPaths.size() < MAX_REFS) {
                String p = copyUriToCache(data.getData());
                if (p != null) selectedRefPaths.add(p);
            }
            refreshRefStrip();
        } else if (req == REQ_SAVE_IMAGE && res == RESULT_OK && data != null && data.getData() != null) {
            if (pendingSaveSourcePath != null) {
                copyFileToUri(new File(pendingSaveSourcePath), data.getData(), "Image saved!");
                pendingSaveSourcePath = null;
            }
        }
    }

    private String copyUriToCache(Uri uri) {
        try (InputStream in = getContentResolver().openInputStream(uri)) {
            if (in == null) return null;
            File dst = new File(refCacheDir, "ref_" + System.currentTimeMillis() + "_" + rng.nextInt(1000) + ".png");
            Bitmap bmp = BitmapFactory.decodeStream(in);
            if (bmp == null) return null;
            try (FileOutputStream out = new FileOutputStream(dst)) {
                bmp.compress(Bitmap.CompressFormat.PNG, 100, out);
            }
            return dst.getAbsolutePath();
        } catch (Exception e) {
            return null;
        }
    }

    private void refreshRefStrip() {
        i2iRefLabel.setText("Reference Images (" + selectedRefPaths.size() + " / " + MAX_REFS + ")");
        i2iRefStrip.removeAllViews();
        if (selectedRefPaths.isEmpty()) {
            TextView tv = new TextView(this);
            tv.setText("No images selected. Tap '+ Pick Images' (up to 5).");
            tv.setTextColor(Color.parseColor("#9CA3AF"));
            tv.setTextSize(12f);
            i2iRefStrip.addView(tv);
            return;
        }
        int sz = dp(82);
        for (int i = 0; i < selectedRefPaths.size(); i++) {
            final int idx = i;
            FrameLayout box = new FrameLayout(this);
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(sz, sz);
            lp.setMargins(0, 0, dp(8), 0);
            box.setLayoutParams(lp);

            ImageView iv = new ImageView(this);
            iv.setLayoutParams(new FrameLayout.LayoutParams(sz, sz));
            iv.setScaleType(ImageView.ScaleType.CENTER_CROP);
            BitmapFactory.Options bo = new BitmapFactory.Options();
            bo.inSampleSize = 2;
            iv.setImageBitmap(BitmapFactory.decodeFile(selectedRefPaths.get(i), bo));

            TextView badge = new TextView(this);
            badge.setText(" #" + (i + 1) + " × ");
            badge.setTextColor(Color.WHITE);
            badge.setTextSize(10f);
            badge.setBackgroundColor(Color.parseColor("#AA111827"));
            FrameLayout.LayoutParams blp = new FrameLayout.LayoutParams(
                    FrameLayout.LayoutParams.WRAP_CONTENT, FrameLayout.LayoutParams.WRAP_CONTENT, Gravity.TOP | Gravity.END);
            badge.setLayoutParams(blp);

            box.addView(iv);
            box.addView(badge);
            box.setOnClickListener(v -> {
                selectedRefPaths.remove(idx);
                refreshRefStrip();
            });
            i2iRefStrip.addView(box);
        }
    }

    // ------------------------------------------------------------------ TAB 4: Queue

    private void setupQueueTab() {
        btnQueuePauseResume.setOnClickListener(v -> {
            if (queue.isPaused()) {
                queue.resumeAll();
            } else {
                queue.pauseAll();
            }
        });
        findViewById(R.id.btn_queue_clear_done).setOnClickListener(v -> queue.clearCompleted());
    }

    private void refreshQueueUI() {
        List<JobQueueManager.Job> list = queue.snapshot();
        int running = 0, queued = 0, done = 0, err = 0;
        for (JobQueueManager.Job j : list) {
            if (j.status == JobQueueManager.Status.RUNNING) running++;
            else if (j.status == JobQueueManager.Status.QUEUED) queued++;
            else if (j.status == JobQueueManager.Status.DONE) done++;
            else err++;
        }

        navQueue.setText((running + queued) > 0
                ? ("History\n(" + (running + queued) + " active)")
                : ("History\n(" + list.size() + ")"));
        boolean paused = queue.isPaused();
        queueSummary.setText(String.format(Locale.US, "%sRun:%d · Wait:%d · Done:%d · Err:%d",
                paused ? "[PAUSED] " : "", running, queued, done, err));
        btnQueuePauseResume.setText(paused ? "Resume All" : "Pause All");
        btnQueuePauseResume.setBackgroundTintList(android.content.res.ColorStateList.valueOf(
                paused ? Color.parseColor("#059669") : Color.parseColor("#D97706")));

        queueList.removeAllViews();
        if (list.isEmpty()) {
            TextView empty = new TextView(this);
            empty.setText("No history yet.\nCreate a task in Text → Image or Image → Image.");
            empty.setGravity(Gravity.CENTER);
            empty.setPadding(0, dp(48), 0, 0);
            empty.setTextColor(Color.parseColor("#6B7280"));
            queueList.addView(empty);
            return;
        }

        SimpleDateFormat dateFmt = new SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.US);

        for (JobQueueManager.Job j : list) {
            LinearLayout card = new LinearLayout(this);
            card.setOrientation(LinearLayout.VERTICAL);
            card.setBackgroundColor(Color.WHITE);
            card.setElevation(dp(2));
            card.setPadding(dp(12), dp(12), dp(12), dp(12));
            LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            clp.setMargins(0, 0, 0, dp(10));
            card.setLayoutParams(clp);

            // Top row: mode/size/seed + status/time badge
            LinearLayout top = new LinearLayout(this);
            top.setOrientation(LinearLayout.HORIZONTAL);
            top.setGravity(Gravity.CENTER_VERTICAL);

            TextView meta = new TextView(this);
            String modeStr = j.mode == JobQueueManager.Mode.I2I
                    ? ("I2I (" + j.refPaths.size() + " ref)") : "T2I";
            meta.setText(modeStr + " · " + j.width + "×" + j.height + " · seed " + j.seed);
            meta.setTextColor(Color.parseColor("#111827"));
            meta.setTextSize(13f);
            meta.setTypeface(null, android.graphics.Typeface.BOLD);
            meta.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

            TextView st = new TextView(this);
            st.setTextSize(11f);
            st.setPadding(12, 4, 12, 4);
            if (j.status == JobQueueManager.Status.RUNNING) {
                st.setText(String.format(Locale.US, "RUNNING %d%% (%s)", j.progress, formatDuration(j.elapsedMs)));
                st.setTextColor(Color.parseColor("#1D4ED8"));
                st.setBackgroundColor(Color.parseColor("#DBEAFE"));
            } else if (j.status == JobQueueManager.Status.QUEUED) {
                st.setText(paused ? "PAUSED" : "QUEUED");
                st.setTextColor(Color.parseColor("#92400E"));
                st.setBackgroundColor(Color.parseColor("#FEF3C7"));
            } else if (j.status == JobQueueManager.Status.DONE) {
                st.setText("DONE · " + formatDuration(j.elapsedMs));
                st.setTextColor(Color.parseColor("#065F46"));
                st.setBackgroundColor(Color.parseColor("#D1FAE5"));
            } else {
                st.setText("ERROR");
                st.setTextColor(Color.parseColor("#991B1B"));
                st.setBackgroundColor(Color.parseColor("#FEE2E2"));
            }
            top.addView(meta);
            top.addView(st);
            card.addView(top);

            // Timestamp + exact processing time subtitle
            TextView timeTv = new TextView(this);
            String timeStr = dateFmt.format(new Date(j.createdAt));
            if (j.status == JobQueueManager.Status.DONE && j.elapsedMs > 0) {
                timeStr += String.format(Locale.US, " · Processing time: %s (%.1f s)",
                        formatDuration(j.elapsedMs), j.elapsedMs / 1000.0);
            }
            timeTv.setText(timeStr);
            timeTv.setTextColor(Color.parseColor("#6B7280"));
            timeTv.setTextSize(11f);
            timeTv.setPadding(0, dp(2), 0, dp(2));
            card.addView(timeTv);

            TextView promptTv = new TextView(this);
            promptTv.setText(j.prompt);
            promptTv.setTextColor(Color.parseColor("#374151"));
            promptTv.setTextSize(12f);
            promptTv.setMaxLines(3);
            promptTv.setPadding(0, dp(2), 0, dp(6));
            card.addView(promptTv);

            boolean hasImage = j.status == JobQueueManager.Status.DONE
                    && !j.outputPath.isEmpty() && new File(j.outputPath).isFile();

            if (j.status == JobQueueManager.Status.RUNNING) {
                ProgressBar pb = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
                pb.setMax(100);
                pb.setProgress(j.progress);
                card.addView(pb);
            } else if (hasImage) {
                ImageView thumb = new ImageView(this);
                LinearLayout.LayoutParams ilp = new LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT, dp(200));
                ilp.setMargins(0, dp(4), 0, dp(6));
                thumb.setLayoutParams(ilp);
                thumb.setScaleType(ImageView.ScaleType.FIT_CENTER);
                thumb.setBackgroundColor(Color.parseColor("#F3F4F6"));
                thumb.setImageBitmap(decodeThumbnail(j.outputPath, 960));
                thumb.setOnClickListener(v -> showFullImage(j));
                card.addView(thumb);
            } else if (j.status == JobQueueManager.Status.ERROR) {
                TextView errTv = new TextView(this);
                errTv.setText("Error: " + j.error);
                errTv.setTextColor(Color.parseColor("#DC2626"));
                errTv.setTextSize(12f);
                errTv.setPadding(0, 0, 0, dp(6));
                card.addView(errTv);
            }

            // Action buttons row
            LinearLayout actions = new LinearLayout(this);
            actions.setOrientation(LinearLayout.HORIZONTAL);
            actions.setGravity(Gravity.END);

            if (hasImage) {
                Button saveGallery = new Button(this);
                saveGallery.setText("Save");
                saveGallery.setAllCaps(false);
                saveGallery.setTextSize(11f);
                saveGallery.setTextColor(Color.WHITE);
                saveGallery.setBackgroundTintList(android.content.res.ColorStateList.valueOf(Color.parseColor("#059669")));
                saveGallery.setOnClickListener(v -> saveToGallery(j));
                actions.addView(saveGallery);

                Button saveAs = new Button(this);
                saveAs.setText("Save As");
                saveAs.setAllCaps(false);
                saveAs.setTextSize(11f);
                saveAs.setTextColor(Color.WHITE);
                saveAs.setBackgroundTintList(android.content.res.ColorStateList.valueOf(Color.parseColor("#0284C7")));
                saveAs.setOnClickListener(v -> startSaveAs(j));
                actions.addView(saveAs);
            }
            if (j.status == JobQueueManager.Status.ERROR || j.status == JobQueueManager.Status.DONE) {
                Button retry = new Button(this);
                retry.setText(j.status == JobQueueManager.Status.ERROR ? "Retry" : "Re-run");
                retry.setAllCaps(false);
                retry.setTextSize(11f);
                retry.setTextColor(Color.WHITE);
                retry.setBackgroundTintList(android.content.res.ColorStateList.valueOf(Color.parseColor("#2563EB")));
                retry.setOnClickListener(v -> loadJobIntoEditor(j));
                actions.addView(retry);
            }
            if (j.status != JobQueueManager.Status.RUNNING) {
                Button del = new Button(this);
                del.setText("Delete");
                del.setAllCaps(false);
                del.setTextSize(11f);
                del.setTextColor(Color.parseColor("#374151"));
                del.setBackgroundTintList(android.content.res.ColorStateList.valueOf(Color.parseColor("#E5E7EB")));
                del.setOnClickListener(v -> queue.removeJob(j.id));
                actions.addView(del);
            }
            if (actions.getChildCount() > 0) card.addView(actions);
            queueList.addView(card);
        }
    }

    private void loadJobIntoEditor(JobQueueManager.Job j) {
        boolean hasImg = j.status == JobQueueManager.Status.DONE
                && !j.outputPath.isEmpty() && new File(j.outputPath).isFile();
        String resultHeader = String.format(Locale.US, "Previous Result · %d×%d · seed %d · %s",
                j.width, j.height, j.seed, formatDuration(j.elapsedMs));

        if (j.mode == JobQueueManager.Mode.T2I) {
            t2iPrompt.setText(j.prompt);
            t2iSeed.setText(String.valueOf(j.seed));
            selectSizeInSpinner(t2iSizeSpinner, t2iCustomRow, t2iCustomW, t2iCustomH, j.width, j.height);
            if (hasImg) {
                t2iLastResultMeta.setText(resultHeader);
                t2iLastResultImg.setImageBitmap(decodeThumbnail(j.outputPath, 960));
                t2iLastResultImg.setOnClickListener(v -> showFullImage(j));
                t2iLastResultCard.setVisibility(View.VISIBLE);
            } else {
                t2iLastResultCard.setVisibility(View.GONE);
            }
            switchTab(1);
            Toast.makeText(this, "Loaded parameters & result into Text → Image", Toast.LENGTH_SHORT).show();
        } else {
            i2iPrompt.setText(j.prompt);
            i2iSeed.setText(String.valueOf(j.seed));
            selectSizeInSpinner(i2iSizeSpinner, i2iCustomRow, i2iCustomW, i2iCustomH, j.width, j.height);
            selectedRefPaths.clear();
            for (String p : j.refPaths) {
                if (new File(p).isFile() && selectedRefPaths.size() < MAX_REFS) {
                    selectedRefPaths.add(p);
                }
            }
            refreshRefStrip();
            if (hasImg) {
                i2iLastResultMeta.setText(resultHeader);
                i2iLastResultImg.setImageBitmap(decodeThumbnail(j.outputPath, 960));
                i2iLastResultImg.setOnClickListener(v -> showFullImage(j));
                i2iLastResultCard.setVisibility(View.VISIBLE);
            } else {
                i2iLastResultCard.setVisibility(View.GONE);
            }
            switchTab(2);
            Toast.makeText(this, "Loaded parameters, references & result into Image → Image", Toast.LENGTH_SHORT).show();
        }
    }

    private void selectSizeInSpinner(Spinner sp, View customRow, EditText cw, EditText ch, int w, int h) {
        int match = -1;
        for (int i = 0; i < PRESETS.length; i++) {
            if (!PRESETS[i].custom && PRESETS[i].w == w && PRESETS[i].h == h) {
                match = i;
                break;
            }
        }
        if (match >= 0) {
            sp.setSelection(match);
            customRow.setVisibility(View.GONE);
        } else {
            sp.setSelection(PRESETS.length - 1);
            cw.setText(String.valueOf(w));
            ch.setText(String.valueOf(h));
            customRow.setVisibility(View.VISIBLE);
        }
    }

    private void showFullImage(JobQueueManager.Job j) {
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(dp(12), dp(8), dp(12), dp(8));

        ImageView iv = new ImageView(this);
        iv.setAdjustViewBounds(true);
        iv.setImageBitmap(BitmapFactory.decodeFile(j.outputPath));
        box.addView(iv);

        TextView info = new TextView(this);
        info.setPadding(0, dp(8), 0, 0);
        info.setTextSize(12f);
        info.setTextColor(Color.parseColor("#374151"));
        info.setText(String.format(Locale.US, "Size: %d×%d · Seed: %d · Time: %s (%.1f s)\nPrompt: %s",
                j.width, j.height, j.seed, formatDuration(j.elapsedMs), j.elapsedMs / 1000.0, j.prompt));
        box.addView(info);

        new AlertDialog.Builder(this)
                .setTitle("History Preview")
                .setView(box)
                .setPositiveButton("Save to Gallery", (d, w) -> saveToGallery(j))
                .setNeutralButton("Save As...", (d, w) -> startSaveAs(j))
                .setNegativeButton("Close", null)
                .show();
    }

    private String suggestedFileName(JobQueueManager.Job j) {
        String prefix = j.mode == JobQueueManager.Mode.I2I ? "qi21_edit_" : "qi21_t2i_";
        return prefix + j.width + "x" + j.height + "_s" + j.seed + "_" + j.id + ".png";
    }

    private void saveToGallery(JobQueueManager.Job j) {
        File src = new File(j.outputPath);
        if (!src.isFile()) {
            Toast.makeText(this, "Image file not found", Toast.LENGTH_SHORT).show();
            return;
        }
        String fileName = suggestedFileName(j);
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                ContentValues cv = new ContentValues();
                cv.put(MediaStore.Images.Media.DISPLAY_NAME, fileName);
                cv.put(MediaStore.Images.Media.MIME_TYPE, "image/png");
                cv.put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/QwenImage21");
                Uri uri = getContentResolver().insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, cv);
                if (uri == null) throw new IllegalStateException("MediaStore insert returned null");
                copyFileToUri(src, uri, "Saved to Pictures/QwenImage21/" + fileName);
            } else {
                File dir = new File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_PICTURES), "QwenImage21");
                dir.mkdirs();
                File dst = new File(dir, fileName);
                try (InputStream in = new FileInputStream(src); OutputStream out = new FileOutputStream(dst)) {
                    byte[] buf = new byte[65536];
                    int n;
                    while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
                }
                Toast.makeText(this, "Saved to " + dst.getAbsolutePath(), Toast.LENGTH_LONG).show();
            }
        } catch (Exception e) {
            Toast.makeText(this, "Save failed: " + e.getMessage(), Toast.LENGTH_LONG).show();
        }
    }

    private void startSaveAs(JobQueueManager.Job j) {
        File src = new File(j.outputPath);
        if (!src.isFile()) {
            Toast.makeText(this, "Image file not found", Toast.LENGTH_SHORT).show();
            return;
        }
        pendingSaveSourcePath = src.getAbsolutePath();
        Intent intent = new Intent(Intent.ACTION_CREATE_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("image/png");
        intent.putExtra(Intent.EXTRA_TITLE, suggestedFileName(j));
        startActivityForResult(intent, REQ_SAVE_IMAGE);
    }

    private void copyFileToUri(File src, Uri dstUri, String successMsg) {
        try (InputStream in = new FileInputStream(src);
             OutputStream out = getContentResolver().openOutputStream(dstUri)) {
            if (out == null) throw new IllegalStateException("Cannot open output stream");
            byte[] buf = new byte[65536];
            int n;
            while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
            Toast.makeText(this, successMsg, Toast.LENGTH_LONG).show();
        } catch (Exception e) {
            Toast.makeText(this, "Save failed: " + e.getMessage(), Toast.LENGTH_LONG).show();
        }
    }

    private static Bitmap decodeThumbnail(String path, int maxDim) {
        BitmapFactory.Options opts = new BitmapFactory.Options();
        opts.inJustDecodeBounds = true;
        BitmapFactory.decodeFile(path, opts);
        int sample = 1;
        while ((opts.outWidth / sample) > maxDim || (opts.outHeight / sample) > maxDim) sample *= 2;
        opts.inJustDecodeBounds = false;
        opts.inSampleSize = sample;
        return BitmapFactory.decodeFile(path, opts);
    }

    private static String formatDuration(long ms) {
        double sec = ms / 1000.0;
        if (sec < 60.0) return String.format(Locale.US, "%.1f s", sec);
        long totalSec = Math.round(sec);
        long mins = totalSec / 60;
        long rem = totalSec % 60;
        return String.format(Locale.US, "%dm %02ds", mins, rem);
    }

    // ------------------------------------------------------------------ Helpers

    private int[] resolveSize(Spinner sp, EditText cw, EditText ch) {
        SizePreset p = PRESETS[sp.getSelectedItemPosition()];
        if (!p.custom) return new int[]{p.w, p.h};
        int w = snap32(parseIntOr(cw.getText().toString(), 512));
        int h = snap32(parseIntOr(ch.getText().toString(), 512));
        cw.setText(String.valueOf(w));
        ch.setText(String.valueOf(h));
        return new int[]{w, h};
    }

    private static int snap32(int v) {
        v = Math.max(128, Math.min(2048, v));
        return Math.max(128, ((v + 16) / 32) * 32);
    }

    private static int parseIntOr(String s, int def) {
        try { return Integer.parseInt(s.trim()); } catch (Exception e) { return def; }
    }

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

    private static String formatSize(long bytes) {
        if (bytes >= (1L << 30)) return String.format(Locale.US, "%.2f GB", bytes / (double) (1L << 30));
        if (bytes >= (1L << 20)) return String.format(Locale.US, "%.1f MB", bytes / (double) (1L << 20));
        if (bytes >= 1024) return String.format(Locale.US, "%.1f KB", bytes / 1024.0);
        return bytes + " B";
    }
}
