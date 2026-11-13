// Run by tests/test_web_js.py: node tests/js/lib_cases.js <path to web/lib.js>
// Prints one JSON object with the result of each case.
"use strict";
const lib = require(process.argv[2]);

async function collect(chunks) {
  const enc = new TextEncoder();
  const body = new ReadableStream({
    start(c) { for (const ch of chunks) c.enqueue(enc.encode(ch)); c.close(); },
  });
  const out = [];
  for await (const ev of lib.sseEvents(body)) out.push(ev);
  return out;
}

(async () => {
  const one = new Set([1]);
  const r = (t, nums = one) => lib.renderMarkdown(t, nums, "m1");
  const out = {
    img: r('<img src=x onerror="alert(1)">'),
    boldTag: r("**<b>x</b>**"),
    tableCell: r('| a | b |\n|---|---|\n| "q" <script>x</script> | [1] |'),
    cites: r("Fee [1] and [3] in [2024]."),
    olBlank: r("1. one\n\n2. two\n\n3. three"),
    olStart: r("3. three\n4. four"),
    continuation: r("- first\n  more text\n- second"),
    link: r("[click](javascript:alert(1)) ![i](http://x/y.png)"),
    sseSplit: await collect(['data: {"type":"del', 'ta","text":"a"}\n', '\ndata: {"type":"done"}\n\n']),
    sseCrlf: await collect(['data: {"type":"a"}\r', '\n\r\ndata: {"type":"b"}\r\n\r\n']),
    sseNoTrailing: await collect(['data: {"type":"delta","text":"x"}\n\ndata: {"type":"done"}']),
    sseNull: await collect(["data: null\n\ndata: oops\n\n", 'data: {"type":"done"}\n\n']),
  };
  process.stdout.write(JSON.stringify(out));
})();
