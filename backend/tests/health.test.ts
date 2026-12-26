import { describe, it, expect, afterAll, vi } from "vitest";
import request from "supertest";
import { createApp } from "../src/app.js";
import { pool } from "../src/database/pool.js";
import { env } from "../src/config/env.js";

const app = createApp();

afterAll(async () => {
  await pool.end();
});

describe("VISORA API Health", () => {
  it("returns healthy application status", async () => {
    const res = await request(app)
      .get("/api/v1/health");

    expect(res.status).toBe(200);
    expect(res.body.success).toBe(true);
    expect(res.body.data.application).toBe("VISORA");
    expect(res.body.data.status).toBe("healthy");
  });

  it("returns valid uptime and timestamp", async () => {
    const res = await request(app)
      .get("/api/v1/health");

    expect(res.body.data.uptime).toBeGreaterThanOrEqual(0);
    expect(Date.parse(res.body.data.timestamp)).not.toBeNaN();
  });

  it("returns JSON responses", async () => {
    const res = await request(app)
      .get("/api/v1/health");

    expect(res.headers["content-type"]).toContain("application/json");
  });
});

describe("Database Readiness", () => {
  it("connects to PostgreSQL and verifies pgvector", async () => {
    const res = await request(app)
      .get("/api/v1/health/ready");

    expect(res.status).toBe(200);
    expect(res.body.data.database).toBe("connected");
    expect(res.body.data.pgvector).toBeTruthy();
    expect(res.body.data.schema).toBe("available");
  });

  it("handles database failures safely", async () => {
    const spy = vi.spyOn(pool, "query")
      .mockImplementationOnce(() => {
        throw new Error("Simulated database failure");
      });

    try {
      const res = await request(app)
        .get("/api/v1/health/ready");

      expect(res.status).toBe(503);
      expect(res.body.success).toBe(false);
      expect(res.body.error.code).toBe("SERVICE_UNAVAILABLE");
      expect(res.text).not.toContain("Simulated database failure");
    } finally {
      spy.mockRestore();
    }
  });
});

describe("Error Handling", () => {
  it("returns 404 for unknown endpoints", async () => {
    const res = await request(app)
      .get("/api/v1/unknown");

    expect(res.status).toBe(404);
    expect(res.body.success).toBe(false);
    expect(res.body.error.code).toBe("ROUTE_NOT_FOUND");
  });

  it("rejects invalid JSON", async () => {
    const res = await request(app)
      .post("/api/v1/unknown")
      .set("Content-Type", "application/json")
      .send('{"invalid":');

    expect(res.status).toBe(400);
    expect(res.body.error.code).toBe("INVALID_JSON");
  });

  it("rejects oversized JSON requests", async () => {
    const res = await request(app)
      .post("/api/v1/unknown")
      .send({ text: "a".repeat(1100000) });

    expect(res.status).toBe(413);
    expect(res.body.error.code).toBe("PAYLOAD_TOO_LARGE");
  });
});

describe("Security Headers", () => {
  it("hides Express identification", async () => {
    const res = await request(app)
      .get("/api/v1/health");

    expect(res.headers["x-powered-by"]).toBeUndefined();
  });

  it("prevents MIME sniffing", async () => {
    const res = await request(app)
      .get("/api/v1/health");

    expect(res.headers["x-content-type-options"]).toBe("nosniff");
  });

  it("includes content security policy", async () => {
    const res = await request(app)
      .get("/api/v1/health");

    expect(res.headers["content-security-policy"]).toBeDefined();
  });

  it("allows configured frontend origin", async () => {
    const res = await request(app)
      .get("/api/v1/health")
      .set("Origin", env.FRONTEND_URL);

    expect(res.headers["access-control-allow-origin"])
      .toBe(env.FRONTEND_URL);
  });

  it("does not authorize an unknown origin", async () => {
    const res = await request(app)
      .get("/api/v1/health")
      .set("Origin", "https://unknown.example");

    expect(res.headers["access-control-allow-origin"])
      .not.toBe("https://unknown.example");
  });
});
