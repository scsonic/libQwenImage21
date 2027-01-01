package com.scsonic.qwenimage21.demo;

import android.content.Context;
import android.os.Handler;
import android.os.Looper;

import com.scsonic.qwenimage21.QwenImage21;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.UUID;

/**
 * Persistent background job queue for Text-to-Image and Image-to-Image generation.
 * Remembers completed, running, queued, and failed tasks across restarts; supports pause/resume
 * and one-tap retry with a randomized seed.
 */
public final class JobQueueManager {
    public enum Status { QUEUED, RUNNING, DONE, ERROR }
    public enum Mode { T2I, I2I }

    public static final class Job {
        public String id;
        public Mode mode;
        public String prompt;
        public List<String> refPaths = new ArrayList<>();
        public int width;
        public int height;
        public int seed;
        public Status status = Status.QUEUED;
        public int progress = 0;
        public long elapsedMs = 0;
        public String outputPath = "";
        public String error = "";
        public long createdAt = System.currentTimeMillis();
    }

    public interface Listener {
        void onQueueChanged();
    }

    private final File modelDir;
    private final File outputsDir;
    private final File queueFile;
    private final List<Job> jobs = new ArrayList<>();
    private final Handler mainHandler = new Handler(Looper.getMainLooper());
    private final Random rng = new Random();
    private final Object lock = new Object();

    private Listener listener;
    private boolean paused = false;
    private boolean workerRunning = false;
    private boolean shutdown = false;
    private volatile int backendMode = QwenImage21.BACKEND_AUTO;
    private volatile boolean useDitQ8 = false;
    private volatile boolean useTextEncoder4B = false;
    private volatile boolean useDit4Step = false;
    private volatile boolean useLiteCa = false;

    public void setStreamingConfig(int backendMode, boolean useDitQ8, boolean useTextEncoder4B,
                                   boolean useDit4Step, boolean useLiteCa) {
        this.backendMode = backendMode;
        this.useDitQ8 = useDitQ8;
        this.useTextEncoder4B = useTextEncoder4B;
        this.useDit4Step = useDit4Step;
        this.useLiteCa = useLiteCa;
    }

    public void setStreamingConfig(int backendMode, boolean useDitQ8, boolean useTextEncoder4B) {
        setStreamingConfig(backendMode, useDitQ8, useTextEncoder4B, false, false);
    }

    public JobQueueManager(Context context, File modelDir) {
        this.modelDir = modelDir;
        File base = context.getExternalFilesDir(null);
        if (base == null) base = context.getFilesDir();
        this.outputsDir = new File(base, "outputs");
        this.outputsDir.mkdirs();
        this.queueFile = new File(base, "job_queue.json");
        load();
    }

    public void setListener(Listener l) {
        synchronized (lock) {
            this.listener = l;
            maybeStartWorkerLocked();
        }
    }

    public boolean isPaused() {
        synchronized (lock) { return paused; }
    }

    public List<Job> snapshot() {
        synchronized (lock) {
            List<Job> copy = new ArrayList<>(jobs.size());
            for (Job j : jobs) {
                Job c = new Job();
                c.id = j.id;
                c.mode = j.mode;
                c.prompt = j.prompt;
                c.refPaths = new ArrayList<>(j.refPaths);
                c.width = j.width;
                c.height = j.height;
                c.seed = j.seed;
                c.status = j.status;
                c.progress = j.progress;
                c.elapsedMs = j.elapsedMs;
                c.outputPath = j.outputPath;
                c.error = j.error;
                c.createdAt = j.createdAt;
                copy.add(c);
            }
            return copy;
        }
    }

    public int activeCount() {
        synchronized (lock) {
            int n = 0;
            for (Job j : jobs) {
                if (j.status == Status.QUEUED || j.status == Status.RUNNING) n++;
            }
            return n;
        }
    }

    public Job enqueue(Mode mode, String prompt, List<String> refPaths, int width, int height, int seed) {
        Job j = new Job();
        j.id = UUID.randomUUID().toString().substring(0, 8);
        j.mode = mode;
        j.prompt = prompt;
        if (refPaths != null) j.refPaths.addAll(refPaths);
        j.width = Math.max(128, (width / 32) * 32);
        j.height = Math.max(128, (height / 32) * 32);
        j.seed = seed;
        j.status = Status.QUEUED;
        synchronized (lock) {
            jobs.add(0, j);
            saveLocked();
            maybeStartWorkerLocked();
        }
        notifyChanged();
        return j;
    }

    public Job retryWithRandomSeed(String jobId) {
        Job src = null;
        synchronized (lock) {
            for (Job j : jobs) {
                if (j.id.equals(jobId)) { src = j; break; }
            }
        }
        if (src == null) return null;
        int newSeed = 1 + rng.nextInt(999_999);
        return enqueue(src.mode, src.prompt, src.refPaths, src.width, src.height, newSeed);
    }

    public void pauseAll() {
        synchronized (lock) {
            paused = true;
        }
        notifyChanged();
    }

    public void resumeAll() {
        synchronized (lock) {
            paused = false;
            maybeStartWorkerLocked();
        }
        notifyChanged();
    }

    public void removeJob(String jobId) {
        synchronized (lock) {
            for (int i = 0; i < jobs.size(); i++) {
                if (jobs.get(i).id.equals(jobId) && jobs.get(i).status != Status.RUNNING) {
                    jobs.remove(i);
                    saveLocked();
                    break;
                }
            }
        }
        notifyChanged();
    }

    public void clearCompleted() {
        synchronized (lock) {
            jobs.removeIf(j -> j.status == Status.DONE);
            saveLocked();
        }
        notifyChanged();
    }

    public void shutdown() {
        synchronized (lock) {
            shutdown = true;
        }
    }

    private void maybeStartWorkerLocked() {
        if (workerRunning || paused || shutdown) return;
        boolean hasQueued = false;
        for (Job j : jobs) {
            if (j.status == Status.QUEUED) { hasQueued = true; break; }
        }
        if (!hasQueued) return;
        workerRunning = true;
        new Thread(this::workerLoop, "Qi21QueueWorker").start();
    }

    private void workerLoop() {
        while (true) {
            Job next = null;
            synchronized (lock) {
                if (paused || shutdown) {
                    workerRunning = false;
                    return;
                }
                // Pick oldest QUEUED job (FIFO)
                for (int i = jobs.size() - 1; i >= 0; i--) {
                    if (jobs.get(i).status == Status.QUEUED) {
                        next = jobs.get(i);
                        next.status = Status.RUNNING;
                        next.progress = 1;
                        next.error = "";
                        saveLocked();
                        break;
                    }
                }
                if (next == null) {
                    workerRunning = false;
                    return;
                }
            }
            notifyChanged();
            runOneJob(next);
        }
    }

    private void runOneJob(Job job) {
        long t0 = System.currentTimeMillis();
        File outFile = new File(outputsDir, "qi21_" + job.id + "_" + System.currentTimeMillis() + ".png");
        try {
            QwenImage21.Options opts = new QwenImage21.Options();
            opts.useGpu = true;
            opts.textEncoderOnCpu = true;
            opts.tinyVae = true;
            opts.vaeOnCpu = false;
            opts.keepModelsLoaded = false;
            opts.threads = 4;

            try (QwenImage21 qi = new QwenImage21(modelDir, opts)) {
                qi.setStreamingConfig(backendMode, useDitQ8, useTextEncoder4B, useDit4Step, useLiteCa);
                QwenImage21.ProgressListener pl = p -> {
                    synchronized (lock) {
                        job.progress = p;
                        job.elapsedMs = System.currentTimeMillis() - t0;
                    }
                    notifyChanged();
                };
                if (job.mode == Mode.I2I && !job.refPaths.isEmpty()) {
                    List<File> refs = new ArrayList<>();
                    for (String p : job.refPaths) refs.add(new File(p));
                    qi.editMulti(job.prompt, refs, job.width, job.height, job.seed, outFile, pl);
                } else {
                    qi.generate(job.prompt, job.width, job.height, 2, job.seed, outFile, pl);
                }
            }
            synchronized (lock) {
                job.status = Status.DONE;
                job.progress = 100;
                job.elapsedMs = System.currentTimeMillis() - t0;
                job.outputPath = outFile.getAbsolutePath();
                saveLocked();
            }
        } catch (Throwable t) {
            synchronized (lock) {
                job.status = Status.ERROR;
                job.elapsedMs = System.currentTimeMillis() - t0;
                job.error = t.getMessage() != null ? t.getMessage() : t.getClass().getSimpleName();
                saveLocked();
            }
        }
        notifyChanged();
    }

    private void notifyChanged() {
        Listener l;
        synchronized (lock) { l = listener; }
        if (l != null) mainHandler.post(l::onQueueChanged);
    }

    private void load() {
        if (!queueFile.isFile()) return;
        try (FileInputStream in = new FileInputStream(queueFile)) {
            byte[] data = new byte[(int) queueFile.length()];
            int n = in.read(data);
            if (n <= 0) return;
            JSONArray arr = new JSONArray(new String(data, 0, n, StandardCharsets.UTF_8));
            for (int i = 0; i < arr.length(); i++) {
                JSONObject o = arr.getJSONObject(i);
                Job j = new Job();
                j.id = o.optString("id", UUID.randomUUID().toString().substring(0, 8));
                j.mode = "I2I".equals(o.optString("mode")) ? Mode.I2I : Mode.T2I;
                j.prompt = o.optString("prompt", "");
                JSONArray r = o.optJSONArray("refs");
                if (r != null) {
                    for (int k = 0; k < r.length(); k++) j.refPaths.add(r.getString(k));
                }
                j.width = o.optInt("width", 512);
                j.height = o.optInt("height", 512);
                j.seed = o.optInt("seed", 42);
                String st = o.optString("status", "DONE");
                if ("RUNNING".equals(st)) {
                    // Interrupted mid-run -> mark as ERROR so user can retry with randomized seed
                    j.status = Status.ERROR;
                    j.error = "Interrupted before completion";
                } else if ("QUEUED".equals(st)) {
                    j.status = Status.QUEUED;
                } else if ("ERROR".equals(st)) {
                    j.status = Status.ERROR;
                    j.error = o.optString("error", "Generation failed");
                } else {
                    j.status = Status.DONE;
                }
                j.progress = o.optInt("progress", j.status == Status.DONE ? 100 : 0);
                j.elapsedMs = o.optLong("elapsedMs", 0);
                j.outputPath = o.optString("outputPath", "");
                j.createdAt = o.optLong("createdAt", System.currentTimeMillis());
                jobs.add(j);
            }
        } catch (Exception ignored) {
        }
    }

    private void saveLocked() {
        try {
            JSONArray arr = new JSONArray();
            for (Job j : jobs) {
                JSONObject o = new JSONObject();
                o.put("id", j.id);
                o.put("mode", j.mode.name());
                o.put("prompt", j.prompt);
                JSONArray r = new JSONArray();
                for (String p : j.refPaths) r.put(p);
                o.put("refs", r);
                o.put("width", j.width);
                o.put("height", j.height);
                o.put("seed", j.seed);
                o.put("status", j.status.name());
                o.put("progress", j.progress);
                o.put("elapsedMs", j.elapsedMs);
                o.put("outputPath", j.outputPath);
                o.put("error", j.error);
                o.put("createdAt", j.createdAt);
                arr.put(o);
            }
            try (FileOutputStream out = new FileOutputStream(queueFile)) {
                out.write(arr.toString().getBytes(StandardCharsets.UTF_8));
            }
        } catch (Exception ignored) {
        }
    }
}
