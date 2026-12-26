import { readdir, readFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { fileURLToPath } from "node:url";
import { pool } from "./pool.js";

const migrationDirectory = fileURLToPath(
  new URL("../../migrations/", import.meta.url)
);

async function migrate(): Promise<void> {
  const client = await pool.connect();

  try {
    console.log("========================================");
    console.log("VISORA - DATABASE MIGRATIONS");
    console.log("========================================");

    await client.query("BEGIN");

    await client.query(
      "SELECT pg_advisory_xact_lock($1)",
      [7654321]
    );

    await client.query(`
      CREATE TABLE IF NOT EXISTS schema_migrations (
        filename TEXT PRIMARY KEY,
        checksum TEXT NOT NULL,
        applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
      )
    `);

    const files = (await readdir(migrationDirectory))
      .filter(file => /^\d{3}_[a-z0-9_]+\.sql$/.test(file))
      .sort();

    if (files.length === 0) {
      throw new Error("No migration files found");
    }

    const applied = await client.query<{
      filename: string;
      checksum: string;
    }>(
      "SELECT filename, checksum FROM schema_migrations"
    );

    const existing = new Map(
      applied.rows.map(row => [row.filename, row.checksum])
    );

    for (const filename of existing.keys()) {
      if (!files.includes(filename)) {
        throw new Error(`Missing migration: ${filename}`);
      }
    }

    let count = 0;

    for (const file of files) {
      const sql = await readFile(
        `${migrationDirectory}/${file}`,
        "utf8"
      );

      if (!sql.trim()) {
        throw new Error(`Empty migration: ${file}`);
      }

      const checksum = createHash("sha256")
        .update(sql)
        .digest("hex");

      const previousChecksum = existing.get(file);

      if (previousChecksum !== undefined) {
        if (previousChecksum !== checksum) {
          throw new Error(`Modified migration: ${file}`);
        }

        console.log(`[SKIP] ${file}`);
        continue;
      }

      console.log(`[RUN] ${file}`);

      await client.query(sql);

      await client.query(
        `INSERT INTO schema_migrations
         (filename, checksum)
         VALUES ($1, $2)`,
        [file, checksum]
      );

      count++;
    }

    await client.query("COMMIT");

    console.log(`Migrations applied: ${count}`);
    console.log("DATABASE MIGRATION SUCCESSFUL");

  } catch (error) {
    await client.query("ROLLBACK");
    throw error;
  } finally {
    client.release();
  }
}

migrate()
  .catch((error: unknown) => {
    console.error(
      "Migration failed:",
      error instanceof Error ? error.message : error
    );

    process.exitCode = 1;
  })
  .finally(async () => {
    await pool.end();
  });
