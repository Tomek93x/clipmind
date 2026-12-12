// Copies the browser builds of the JS dependencies next to the app's own scripts.
import { copyFileSync, mkdirSync } from "node:fs";

const out = "src/clipmind/web/static/vendor";
mkdirSync(out, { recursive: true });
copyFileSync("node_modules/htmx.org/dist/htmx.min.js", `${out}/htmx.min.js`);
copyFileSync("node_modules/hls.js/dist/hls.min.js", `${out}/hls.min.js`);
