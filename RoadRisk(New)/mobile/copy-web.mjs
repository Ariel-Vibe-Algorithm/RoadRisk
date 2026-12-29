// Build www/ for the installed app: the web app from ../docs/app plus the native bridge (native-src.js).
//   npm run web     (npm run apk builds the Android app after it)
import { build } from "esbuild";
import { copyFileSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";

const SRC = "../docs/app", OUT = "www";
rmSync(OUT, { recursive: true, force: true });
mkdirSync(OUT);
for (const f of ["data.json", "model.bin", "model.js", "match.js", "roads.bin", "logo.svg", "qr.svg"]) copyFileSync(`${SRC}/${f}`, `${OUT}/${f}`);

await build({ entryPoints: ["native-src.js"], bundle: true, format: "iife", target: "es2020", minify: true, outfile: `${OUT}/native.js` });

// load the bridge before the page's own script, so the page sees window.RRNative from the start
const html = readFileSync(`${SRC}/index.html`, "utf8");
if (!html.includes("</head>")) throw new Error("index.html has no </head>");
writeFileSync(`${OUT}/index.html`, html.replace("</head>", '<script src="native.js"></script>\n</head>'));
console.log(`www/ ready from ${SRC}`);
