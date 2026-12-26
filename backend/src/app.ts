import researchRoutes from "./routes/research.routes.js";
import searchRoutes from "./routes/search.routes.js";
import videoRoutes from "./routes/video.routes.js";
import express from "express";
import cors from "cors";
import helmet from "helmet";
import compression from "compression";
import { pinoHttp } from "pino-http";
import { randomUUID } from "node:crypto";
import { env } from "./config/env.js";
import { pool } from "./database/pool.js";
import { errorHandler, notFound } from "./middleware/errors.js";

export function createApp() {
  const app = express();

  app.disable("x-powered-by");

  app.use(pinoHttp({
    genReqId: () => randomUUID(),
    redact: [
      "req.headers.authorization",
      "req.headers.cookie"
    ]
  }));

  app.use(helmet());

  app.use(cors({
    origin: env.FRONTEND_URL,
    methods: ["GET", "POST", "PUT", "PATCH", "DELETE"],
    allowedHeaders: ["Content-Type", "Authorization"]
  }));

  app.use(compression());
  app.use(express.json({ limit: "1mb" }));

  app.get("/api/v1/health", (_req, res) => {
    res.json({
      success: true,
      data: {
        application: "VISORA",
        version: "1.0.0",
        status: "healthy",
        uptime: Math.floor(process.uptime()),
        timestamp: new Date().toISOString()
      }
    });
  });

  app.get("/api/v1/health/ready", async (req, res) => {
    try {
      const result = await pool.query(`
        SELECT
          current_database() AS database,
          (SELECT extversion FROM pg_extension
           WHERE extname = 'vector') AS vector_version,
          to_regclass('public.videos') IS NOT NULL AS schema_ready
      `);

      const row = result.rows[0];

      if (!row?.vector_version || !row.schema_ready) {
        throw new Error("Database dependencies unavailable");
      }

      res.json({
        success: true,
        data: {
          status: "ready",
          database: "connected",
          pgvector: row.vector_version,
          schema: "available",
          timestamp: new Date().toISOString()
        }
      });

    } catch (error) {
      req.log.error({ err: error }, "Readiness check failed");

      res.status(503).json({
        success: false,
        error: {
          code: "SERVICE_UNAVAILABLE",
          message: "Database service unavailable"
        }
      });
    }
  });

  app.use("/api/v1/videos", videoRoutes);

  app.use("/api/v1/search", searchRoutes);

  app.use("/api/v1/research", researchRoutes);

  app.use(notFound);
  app.use(errorHandler);

  return app;
}
