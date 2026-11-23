// Server-Sent Events parser for fetch() streams (EventSource cannot POST a JSON body).
// feed() takes raw text as it arrives - chunks can end anywhere, even inside a line - and calls
// onEvent(event, data) for every complete event block ("event: x\ndata: {...}\n\n"). data is parsed as JSON.
export function createSSEParser(onEvent) {
  let buf = "";
  const emit = (block) => {
    let event = "message";
    const data = [];
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
    }
    if (!data.length) return;
    const raw = data.join("\n");
    let parsed;
    try {
      parsed = JSON.parse(raw);
    } catch {
      parsed = raw;
    }
    onEvent(event, parsed);
  };
  return {
    feed(text) {
      buf += text.replace(/\r\n/g, "\n");
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        emit(buf.slice(0, i));
        buf = buf.slice(i + 2);
      }
    },
    end() {
      if (buf.trim()) emit(buf);
      buf = "";
    },
  };
}
