#!/usr/bin/env node

const [url, timeoutText = "3600000"] = process.argv.slice(2);
if (!url) throw new Error("usage: run-benchmark.mjs URL [timeout-ms]");
const timeout = Number(timeoutText);
const endpoint = "http://127.0.0.1:9222";

for (let attempt = 0; ; attempt += 1) {
  try {
    const response = await fetch(`${endpoint}/json/new?${encodeURIComponent(url)}`, { method: "PUT" });
    if (!response.ok) throw new Error(`CDP page: HTTP ${response.status}`);
    const page = await response.json();
    const socket = new WebSocket(page.webSocketDebuggerUrl);
    const pending = new Map();
    let sequence = 0;
    socket.addEventListener("message", (event) => {
      const message = JSON.parse(String(event.data));
      const waiter = pending.get(message.id);
      if (!waiter) return;
      pending.delete(message.id);
      if (message.error) waiter.reject(new Error(message.error.message));
      else waiter.resolve(message.result);
    });
    await new Promise((resolve, reject) => {
      socket.addEventListener("open", resolve, { once: true });
      socket.addEventListener("error", reject, { once: true });
    });
    const send = (method, params = {}) => new Promise((resolve, reject) => {
      const id = ++sequence;
      pending.set(id, { resolve, reject });
      socket.send(JSON.stringify({ id, method, params }));
    });
    await send("Runtime.enable");
    const deadline = Date.now() + timeout;
    for (;;) {
      if (Date.now() > deadline) throw new Error(`benchmark timed out after ${timeout} ms`);
      const responseValue = await send("Runtime.evaluate", {
        expression: "window.benchmarkDone ? ({done:true,error:window.benchmarkError,result:window.benchmarkResult}) : ({done:false})",
        returnByValue: true,
      });
      const value = responseValue.result.value;
      if (value.done) {
        await send("Target.closeTarget", { targetId: page.id });
        if (value.error) throw new Error(value.error);
        process.stdout.write(`${JSON.stringify(value.result)}\n`);
        process.exit(0);
      }
      await new Promise((resolve) => setTimeout(resolve, 1000));
    }
  } catch (error) {
    if (attempt >= 20) throw error;
    await new Promise((resolve) => setTimeout(resolve, 250));
  }
}
