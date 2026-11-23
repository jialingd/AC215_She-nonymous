// A very small Markdown subset for the assistant's answers: paragraphs, "-"/"*"/"1." lists, **bold**, `code`.
// It returns plain data that React renders as elements - never HTML strings - so model output cannot inject markup.

// "a **b** `c`" -> [{t:"text",v:"a "},{t:"b",v:"b"},{t:"text",v:" "},{t:"code",v:"c"}]
export function parseInline(text) {
  const out = [];
  const re = /\*\*([^*]+)\*\*|`([^`]+)`/g;
  let last = 0;
  let m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push({ t: "text", v: text.slice(last, m.index) });
    out.push(m[1] != null ? { t: "b", v: m[1] } : { t: "code", v: m[2] });
    last = re.lastIndex;
  }
  if (last < text.length) out.push({ t: "text", v: text.slice(last) });
  return out;
}

// Blocks separated by blank lines; consecutive list lines form one list.
export function parseBlocks(text) {
  const blocks = [];
  let para = [];
  let list = null;
  const flushPara = () => {
    if (para.length) blocks.push({ type: "p", text: para.join(" ") });
    para = [];
  };
  const flushList = () => {
    if (list) blocks.push(list);
    list = null;
  };
  for (const raw of String(text ?? "").split("\n")) {
    const line = raw.trim();
    const item = line.match(/^(?:[-*•]|\d+[.)])\s+(.*)$/);
    if (!line) {
      flushPara();
      flushList();
    } else if (item) {
      flushPara();
      const ordered = /^\d/.test(line);
      if (!list || list.ordered !== ordered) {
        flushList();
        list = { type: "list", ordered, items: [] };
      }
      list.items.push(item[1]);
    } else {
      flushList();
      para.push(line.replace(/^#{1,6}\s+/, ""));
    }
  }
  flushPara();
  flushList();
  return blocks;
}
