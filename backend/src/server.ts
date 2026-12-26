import { searchWorker } from "./services/search.service.js";
import { createApp } from "./app.js";
import { env } from "./config/env.js";
import { pool } from "./database/pool.js";

const app = createApp();

const server = app.listen(env.PORT, "127.0.0.1", () => {
  console.log("========================================");
  console.log("VISORA - VIDEO INTELLIGENCE API");
  console.log("========================================");
  console.log(`Environment: ${env.NODE_ENV}`);
  console.log(`Server: http://127.0.0.1:${env.PORT}`);
  console.log(`Health: http://127.0.0.1:${env.PORT}/api/v1/health`);
  console.log("========================================");
});

let shuttingDown = false;

function shutdown(signal: string) {
  if (shuttingDown) return;
  shuttingDown = true;

  console.log(`Received ${signal}. Shutting down...`);

  const timeout = setTimeout(() => {
    console.error("Shutdown timeout");
    process.exit(1);
  }, 10000);

  timeout.unref();

  server.close(async (error) => {
    try {
      try {
        await searchWorker.shutdown();
      } finally {
        await pool.end();
      }

      if (error) throw error;

      console.log("Database pool closed");
      console.log("VISORA API stopped successfully");
      process.exitCode = 0;
    } catch (shutdownError) {
      console.error(shutdownError);
      process.exitCode = 1;
    } finally {
      clearTimeout(timeout);
    }
  });
}

process.on("SIGINT", () => shutdown("SIGINT"));
process.on("SIGTERM", () => shutdown("SIGTERM"));

server.on("error", (error) => {
  console.error("Server startup failed:", error.message);
  process.exitCode = 1;
});
