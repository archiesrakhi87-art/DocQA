// Prints the browser BM25's top-5 chunk ids for each question (used by tests/test_demo_parity.py).
import fs from "node:fs";
const html = fs.readFileSync(new URL("./index.html", import.meta.url), "utf8");
const code = html.split("// BM25-START")[1].split("// BM25-END")[0];
const { tokenize, buildBM25, topK } = new Function(`${code}; return { tokenize, buildBM25, topK };`)();
const chunks = JSON.parse(fs.readFileSync(new URL("./chunks.json", import.meta.url), "utf8"));
const index = buildBM25(chunks.map((c) => tokenize(c.title + " | " + c.heading + "\n" + c.text)));
const questions = JSON.parse(fs.readFileSync(0, "utf8"));
const out = questions.map((q) => { const s = index.scores(q); return topK(s, 5).map((i) => [chunks[i].id, s[i]]); });
console.log(JSON.stringify(out));
