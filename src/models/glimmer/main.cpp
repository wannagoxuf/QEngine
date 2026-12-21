// glimmer_run: standalone CLI (correctness + quick benchmarks). Usage:
//   glimmer_run --gguf <dir> [--prompt TEXT | --file F] [--n 256] [--temp 0] [--top-k -1] [--top-p 1]
//               [--max-ctx 32768] [--chunk 1024] [--device 0] [--repeat N]
// Prints the generated text and decode tokens/s. Tokenization via llama.cpp's tokenizer (libllama.so).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <chrono>
#include <string>
#include <vector>

#include "engine.h"
#include "tokenizer.h"

int main(int argc, char** argv) {
    // Device visibility: set ONCE at startup, before anything initializes CUDA (libllama's
    // ggml_cuda_init probes every visible card at backend init; changing the env later has no
    // effect). GLIMMER_DEVICES lists the PHYSICAL cards to use ("0,1" = TP2 on GPU0/1); they
    // become visible ordinals 0..n-1, which is what the engine addresses. Default: card 0.
    {
        const char* envd = getenv("GLIMMER_DEVICES");
        std::string vis = (envd && *envd) ? envd : "0";
        setenv("CUDA_VISIBLE_DEVICES", vis.c_str(), 1);
    }
    std::string gguf_dir = "/D/home/wannago/work/models/Muse-Glimmer-1.5-30B-GGUF";
    std::string prompt = "The capital of France is";
    std::string file;
    int n_gen = 64, temp100 = 0, top_k = -1, max_ctx = 32768, chunk = 1024, dev = 0, repeat = 1;
    std::string main_file;
    float top_p = 1.f;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--gguf")) gguf_dir = argv[++i];
        else if (!strcmp(argv[i], "--main")) main_file = argv[++i];
        else if (!strcmp(argv[i], "--prompt")) prompt = argv[++i];
        else if (!strcmp(argv[i], "--file")) file = argv[++i];
        else if (!strcmp(argv[i], "--n")) n_gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--temp")) temp100 = (int)(atof(argv[++i]) * 100);
        else if (!strcmp(argv[i], "--top-k")) top_k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--top-p")) top_p = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--max-ctx")) max_ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--chunk")) chunk = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--device")) dev = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--repeat")) repeat = atoi(argv[++i]);
    }
    bool selftest = false;
    for (int i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--selftest")) selftest = true;
    if (selftest) {
        const int rc = glimmer::q4k_selftest(dev);
        printf(rc == 0 ? "SELFTEST PASS\n" : "SELFTEST FAIL\n");
        return rc;
    }
    if (!file.empty()) {
        FILE* f = fopen(file.c_str(), "rb");
        if (!f) { fprintf(stderr, "cannot open %s\n", file.c_str()); return 1; }
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        prompt.resize(sz);
        fread(&prompt[0], 1, sz, f);
        fclose(f);
    }
    std::string main_gguf = main_file;
    if (main_gguf.empty()) {
        // the single main GGUF of the directory (not mmproj / dflash)
        std::vector<std::string> cands;
        DIR* d = opendir(gguf_dir.c_str());
        if (d) {
            while (dirent* e = readdir(d)) {
                std::string n = e->d_name;
                if (n.size() > 5 && n.compare(n.size() - 5, 5, ".gguf") == 0 &&
                    n.find("mmproj") == std::string::npos && n.find("dflash") == std::string::npos)
                    cands.push_back(n);
            }
            closedir(d);
        }
        if (cands.size() != 1) {
            fprintf(stderr, "glimmer: %d candidate GGUFs in %s (pass --main)\n", (int)cands.size(),
                    gguf_dir.c_str());
            return 1;
        }
        main_gguf = gguf_dir + "/" + cands[0];
    }
    glimmer::Tokenizer tok(main_gguf);
    if (!tok.ok()) return 1;
    std::vector<int> ids = tok.encode(prompt, true);
    printf("prompt tokens: %d\n", (int)ids.size());
    if (getenv("GLIMMER_DUMP_TOK")) {
        FILE* tf = fopen(getenv("GLIMMER_DUMP_TOK"), "wb");
        if (tf) { fwrite(ids.data(), 4, ids.size(), tf); fclose(tf); }
    }

    int batch = 0;
    for (int i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--batch")) batch = atoi(argv[++i]);
    glimmer::Config cfg;
    cfg.gguf_dir = gguf_dir;
    cfg.main_file = main_file;
    // device list: the physical cards of GLIMMER_DEVICES are now visible ordinals 0..n-1
    {
        const char* envd = getenv("GLIMMER_DEVICES");
        if (envd && *envd && strchr(envd, ',')) {
            cfg.devices.clear();
            const char* p = envd;
            while (*p) {
                cfg.devices.push_back((int)cfg.devices.size());  // visible ordinal
                const char* q = strpbrk(p, ", ");
                if (!q) break;
                p = q + 1;
                while (*p == ',' || *p == ' ') p++;
            }
        } else {
            cfg.devices = {dev};
        }
    }
    cfg.max_ctx = max_ctx;
    cfg.chunk = chunk;
    cfg.slots = batch > 0 ? batch : 1;
    glimmer::Engine* e = glimmer::create(cfg);
    if (!e) return 1;
    e->set_sampling(temp100 / 100.f, top_p, top_k, 0.f, 1234);
    if (batch > 0) {
        // batch mode: `batch` prompts (prompt + " i" for distinctness), prefill each into a slot,
        // then step_batch in lockstep for n_gen steps
        std::vector<std::vector<int>> prompts(batch);
        for (int b = 0; b < batch; b++) {
            std::string p2 = prompt + " [" + std::to_string(b) + "]";
            prompts[b] = tok.encode(p2, true);
            int t = e->prefill_slot(b, prompts[b].data(), (int)prompts[b].size());
            if (t < 0) { fprintf(stderr, "prefill_slot %d failed\n", b); return 1; }
            printf("slot %d: prompt %d tok, first %d\n", b, (int)prompts[b].size(), t);
        }
        std::vector<int> cur(batch), out(batch);
        auto t0 = std::chrono::steady_clock::now();
        int total = 0;
        for (int step = 0; step < n_gen; step++) {
            // first step: null tok -> step_batch uses each slot's prefill last_tok
            e->step_batch(step == 0 ? nullptr : cur.data(), out.data());
            for (int b = 0; b < batch; b++) {
                cur[b] = out[b];
                total++;
            }
        }
        auto t1 = std::chrono::steady_clock::now();
        double s = std::chrono::duration<double>(t1 - t0).count();
        printf("BATCH %d slots x %d steps = %d tok in %.3f s -> AGGREGATE %.1f tok/s\n", batch, n_gen,
               total, s, total / s);
        glimmer::destroy(e);
        return 0;
    }

    for (int rep = 0; rep < repeat; rep++) {
        e->reset();
        std::vector<int> gen;
        auto t0 = std::chrono::steady_clock::now();
        int first = e->prefill(ids.data(), (int)ids.size());
        auto t1 = std::chrono::steady_clock::now();
        if (first < 0) { fprintf(stderr, "prefill failed (no room)\n"); return 1; }
        gen.push_back(first);
        while ((int)gen.size() < n_gen) {
            int t = e->decode(gen.back());
            if (t < 0) break;
            gen.push_back(t);
        }
        auto t2 = std::chrono::steady_clock::now();
        double pf_s = std::chrono::duration<double>(t1 - t0).count();
        double dec_s = std::chrono::duration<double>(t2 - t1).count();
        printf("prefill %d tok in %.3f s (%.0f tok/s); decode %d tok in %.3f s (%.1f tok/s)\n",
               (int)ids.size(), pf_s, ids.size() / pf_s, (int)gen.size() - 1, dec_s,
               (gen.size() - 1) / dec_s);
        std::string text = tok.decode(gen);
        printf("--- generated (%d tokens) ---\n%s\n--- end ---\n", (int)gen.size(), text.c_str());
        if (getenv("GLIMMER_DUMP_LOGITS")) {
            // dump the last step's logits for parity comparison with llama.cpp
            std::vector<float> lg(202048);
            e->logits(lg.data(), 1);
            FILE* f = fopen(getenv("GLIMMER_DUMP_LOGITS"), "wb");
            if (f) {
                fwrite(lg.data(), 4, lg.size(), f);
                fclose(f);
                printf("logits dumped to %s\n", getenv("GLIMMER_DUMP_LOGITS"));
            }
        }
    }
    glimmer::destroy(e);
    return 0;
}