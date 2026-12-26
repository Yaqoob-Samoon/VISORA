import { pool } from "./pool.js";

async function checkDatabase() {
  try {
    console.log("========================================");
    console.log("VISORA - DATABASE VERIFICATION");
    console.log("========================================");

    const database = await pool.query(`
      SELECT
        current_database() AS database_name,
        current_user AS username,
        version() AS version
    `);

    console.log("Database:", database.rows[0].database_name);
    console.log("User:", database.rows[0].username);
    console.log("Version:", database.rows[0].version);

    const extension = await pool.query(`
      SELECT extversion
      FROM pg_extension
      WHERE extname = 'vector'
    `);

    if (extension.rows.length === 0) {
      throw new Error("pgvector extension missing");
    }

    console.log(
      "pgvector version:",
      extension.rows[0].extversion
    );

    const vectorTest = await pool.query(`
      SELECT
        '[1,2,3]'::vector <=> '[1,2,3]'::vector
        AS distance
    `);

    const distance = Number(vectorTest.rows[0].distance);

    console.log("Cosine distance:", distance);

    if (!Number.isFinite(distance) || Math.abs(distance) > 1e-6) {
      throw new Error("Vector similarity test failed");
    }

    console.log("[PASS] PostgreSQL connection");
    console.log("[PASS] pgvector extension");
    console.log("[PASS] Vector similarity");

    console.log("DATABASE VERIFICATION COMPLETED");

  } catch (error) {
    console.error("Database verification failed:", error);
    process.exitCode = 1;
  } finally {
    await pool.end();
  }
}

checkDatabase();
