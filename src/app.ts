import { decide, PUBLIC_ROUTES } from "./access.js";
import Fastify, { type FastifyInstance } from "fastify";
import { loadConfig, type PiEmbedConfig } from "./config.js";
import { OllamaEmbeddingProvider } from "./providers/ollama-provider.js";
import { EmbeddingOrchestrator } from "./providers/orchestrator.js";
import { InProcessTransformersProvider } from "./providers/transformers-provider.js";
import { registerCueRoutes } from "./routes/cue-routes.js";
import { registerEmbedRoutes } from "./routes/embed-routes.js";
import { registerModelRoutes } from "./routes/model-routes.js";
import { registerHealthRoutes } from "./system/health.js";
import { CueStore } from "./vector/cue-store.js";
import { VectorLruCache } from "./vector/lru-cache.js";

export interface AppOptions {
  config?: Partial<PiEmbedConfig>;
  orchestrator?: EmbeddingOrchestrator;
  cueStore?: CueStore;
  startHealthLoop?: boolean;
}

export function createApp(options: AppOptions = {}): {
  app: FastifyInstance;
  config: PiEmbedConfig;
  orchestrator: EmbeddingOrchestrator;
  cueStore: CueStore;
} {
  const config: PiEmbedConfig = {
    ...loadConfig(),
    ...options.config,
  };

  const cueStore = options.cueStore ?? new CueStore();

  const orchestrator =
    options.orchestrator ??
    new EmbeddingOrchestrator({
      primary: new OllamaEmbeddingProvider({
        baseUrl: config.ollamaUrl,
        defaultModel: config.ollamaModel,
        timeoutMs: config.ollamaTimeoutMs,
        keepAlive: config.ollamaKeepAlive,
      }),
      fallback: new InProcessTransformersProvider({
        defaultModel: config.inprocessModel,
        quantized: config.inprocessQuantized,
        cacheDir: config.modelCacheDir,
      }),
      cache: new VectorLruCache(config.lruMaxEntries),
      healthCheckIntervalMs: config.healthCheckIntervalMs,
    });

  if (options.startHealthLoop !== false) {
    orchestrator.startHealthLoop();
  }

  const app = Fastify({ logger: false });

  // Access levels (docs/access-levels in piecosystem). `off` serves everything as before.
  const access = config.access ?? { mode: "off" as const, keys: [] };
  if (access.mode !== "off") {
    app.addHook("onRequest", async (request, reply) => {
      const pattern = request.routeOptions?.url ?? (request.url.split("?")[0] ?? "");
      if (PUBLIC_ROUTES.has(`${request.method} ${pattern}`)) return;
      const decision = decide(request.method, pattern, request.headers.authorization, access.keys);
      if (decision.allowed) return;
      if (access.mode === "log") {
        request.log.warn({ event: "access_would_refuse", route: `${request.method} ${pattern}`, required: decision.required, presented: decision.presented ?? null });
        return;
      }
      return reply.code(decision.status).send({ error: decision.status === 401 ? "Unauthorized" : "Forbidden" });
    });
  }

  app.addHook("onClose", async () => {
    orchestrator.stopHealthLoop();
  });

  registerHealthRoutes(app, orchestrator, cueStore);
  registerCueRoutes(app, orchestrator, cueStore, config.defaultThreshold);
  registerModelRoutes(app, orchestrator);
  registerEmbedRoutes(app, orchestrator, config.defaultThreshold);

  return { app, config, orchestrator, cueStore };
}
