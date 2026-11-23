// Unit tests of the chat helpers: the SSE stream parser and the Markdown subset.
import { describe, expect, it } from "vitest";
import { parseBlocks, parseInline } from "./markdown.js";
import { createSSEParser } from "./sse.js";

describe("createSSEParser", () => {
  const collect = () => {
    const got = [];
    return { got, p: createSSEParser((e, d) => got.push([e, d])) };
  };

  it("parses complete events", () => {
    const { got, p } = collect();
    p.feed('event: meta\ndata: {"llm":null}\n\nevent: text\ndata: {"delta":"hi"}\n\n');
    expect(got).toEqual([["meta", { llm: null }], ["text", { delta: "hi" }]]);
  });

  it("handles chunks that split lines and events anywhere", () => {
    const { got, p } = collect();
    const body = 'event: text\ndata: {"delta":"你好"}\n\nevent: done\ndata: {"steps":1}\n\n';
    for (const ch of body) p.feed(ch);
    expect(got).toEqual([["text", { delta: "你好" }], ["done", { steps: 1 }]]);
  });

  it("accepts CRLF, defaults the event name, keeps non-JSON data, flushes at the end", () => {
    const { got, p } = collect();
    p.feed("data: plain\r\n\r\n: comment only\n\nevent: x\ndata: {\"a\":1}");
    p.end();
    expect(got).toEqual([["message", "plain"], ["x", { a: 1 }]]);
  });
});

describe("markdown subset", () => {
  it("splits bold and code spans", () => {
    expect(parseInline("a **b** and `c`")).toEqual([
      { t: "text", v: "a " }, { t: "b", v: "b" }, { t: "text", v: " and " }, { t: "code", v: "c" },
    ]);
    expect(parseInline("<script>")).toEqual([{ t: "text", v: "<script>" }]);
  });

  it("groups paragraphs and lists", () => {
    const md = "## Summary\nFirst line\nsecond line\n\n- one\n* two\n1. three\n\nend";
    expect(parseBlocks(md)).toEqual([
      { type: "p", text: "Summary First line second line" },
      { type: "list", ordered: false, items: ["one", "two"] },
      { type: "list", ordered: true, items: ["three"] },
      { type: "p", text: "end" },
    ]);
    expect(parseBlocks("")).toEqual([]);
  });
});
