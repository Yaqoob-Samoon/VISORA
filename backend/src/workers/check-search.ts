import {
  semanticSearch,
  searchWorker
} from "../services/search.service.js";

import { pool } from "../database/pool.js";

async function main() {
  console.log("================================================");
  console.log("VISORA - DATABASE SEMANTIC SEARCH");
  console.log("================================================");

  const queries = [
    "A colorful television test pattern",
    "Bright colorful geometric shapes",
    "A university classroom",
    "A restaurant with people eating"
  ];

  try {
    for (const query of queries) {
      const result = await semanticSearch(query, 5);

      console.log("\nQUERY:", result.query);
      console.log("Results:", result.result_count);
      console.log("Execution ms:", result.execution_ms);

      for (const item of result.results) {
        console.log("Video:", item.title);
        console.log("Scene:", item.scene_number);
        console.log("Timestamp:", item.timestamp_ms, "ms");
        console.log("Similarity:", item.similarity.toFixed(5));
        console.log(
          "MLP prediction:",
          item.classification?.class_name
        );
      }

      if (result.result_count === 0) {
        throw new Error("Expected the uploaded test video");
      }

      if (!result.results.every(
        item => Number.isFinite(item.similarity)
      )) {
        throw new Error("Invalid similarity scores");
      }
    }

    console.log("\nSEMANTIC SEARCH INTEGRATION PASSED");
  } finally {
    await searchWorker.shutdown();
    await pool.end();
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
