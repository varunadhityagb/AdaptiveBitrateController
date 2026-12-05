// Loads the TypeScript command through Vite, so it can import the app's runtime code directly.
import { fileURLToPath } from "node:url";
import { runnerImport } from "vite";

const root = fileURLToPath(new URL("..", import.meta.url));
const { module } = await runnerImport(fileURLToPath(new URL("./compare.ts", import.meta.url)), {
  root, configFile: false, logLevel: "error", resolve: { alias: { "@": root } },
});
await module.main(process.argv.slice(2));
