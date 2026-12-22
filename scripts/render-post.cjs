// Run from the site root with Pandoc 3 on PATH.
// npm install --no-save --no-package-lock katex@0.16.22
// node scripts/render-post.cjs blog/<slug>.md
const fs = require("node:fs");
const path = require("node:path");
const { execFileSync } = require("node:child_process");
const katex = require("katex");

const repository = "https://github.com/bwieciech/wave-pinn-discovery";
const source = process.argv[2];
const directory = path.join("blog", path.basename(source, ".md"));
const layout = fs.readFileSync("blog/index.html", "utf8");
const preview = layout.match(/<article class="post-preview">[\s\S]*?<\/article>/g)
  ?.find(entry => entry.includes(`href="/${directory}/"`));
const date = preview?.match(/<time\b[^>]*>[^<]+<\/time>/)?.[0];
if (!date) throw new Error(`Missing post date for ${directory} in blog/index.html`);

const html = execFileSync("pandoc", [
  "--from=markdown-smart-implicit_figures", "--to=html5", "--wrap=none", "--mathjax", source
], { encoding: "utf8" });
const title = html.match(/<h1[^>]*>(.*?)<\/h1>/)[1];
const subtitle = html.match(/<p><em>(.*?)<\/em><\/p>/)[1];

function renderMath(_, mode, delimited) {
  // Pandoc escapes the alignment markers in its TeX spans.
  const tex = delimited.slice(2, -2).trim()
    .replaceAll("&lt;", "<").replaceAll("&gt;", ">").replaceAll("&amp;", "&");
  const displayMode = mode === "display";
  const typeset = katex.renderToString(tex, { displayMode, throwOnError: true, strict: "error" })
    .replaceAll("<path ", '<path fill="#61e6be" ');
  if (!displayMode) return typeset;
  return `<div class="scroll" role="region" aria-label="Equation" tabindex="0">${typeset}</div>`;
}

function citations(_, numbers) {
  const links = numbers.split(", ").map(n => `<a href="#ref-${n}">${n}</a>`);
  return `<span class="citation">[${links.join(", ")}]</span>`;
}

const [body, references] = html.split('<h2 id="references">References</h2>');
const article = body
  .replace('<p><em>', '<p class="subtitle"><em>')
  .replace(/<p><strong>(\d+\. [^<]+)<\/strong><\/p>/g, "<h3>$1</h3>")
  .replace(/\[(\d+(?:, \d+)*)\]/g, citations)
  .replace(/<p><img src="([^"]+)" alt="([^"]*)" \/><\/p>\n<p><em>(Figure \d+\.)(.*?)<\/em><\/p>/g,
    '<figure><a href="../$1"><img src="../$1" alt="$2" loading="lazy"></a>\n<figcaption><strong>$3</strong>$4</figcaption></figure>')
  .replace(/<table>\n<colgroup>[\s\S]*?<\/colgroup>/g,
    '<div class="scroll" role="region" aria-label="Held-out benchmark results" tabindex="0">\n<table>')
  .replaceAll("</table>", "</table>\n</div>")
  .replace(/<p>(<span class="math display">[\s\S]*?<\/span>)<\/p>/g, "$1")
  .replace(/<span class="math (inline|display)">([\s\S]*?)<\/span>/g, renderMath)
  .replace('href="wave_discovery.ipynb"', `href="${repository}/blob/master/wave_discovery.ipynb"`)
  .replace('<code>wavepinn/</code>', `<a href="${repository}" title="Project on GitHub"><code>wavepinn/</code></a>`);

const page = layout
  .replace("Bartosz Wieciech · Blog", `${title} · Bartosz Wieciech`)
  .replace("Blog by Bartosz Wieciech.", subtitle)
  .replace('  <link rel="stylesheet" href="/blog/blog.css">',
    '  <link rel="stylesheet" href="/assets/katex/katex.min.css">\n  <link rel="stylesheet" href="/blog/blog.css">')
  .replace(/  <main[\s\S]*?<\/main>/, () => `  <main class="subpage post">
    <a class="back" href="/blog/">← All posts</a>
    <article>
      ${date}
${article.trim()}
<section class="references" aria-labelledby="references">
<h2 id="references">References</h2>
${references.trim().replace(/<p>\[(\d+)\]/g, '<p id="ref-$1">[$1]')}
</section>
    </article>
  </main>`);

fs.mkdirSync(directory, { recursive: true });
fs.writeFileSync(path.join(directory, "index.html"), page);
