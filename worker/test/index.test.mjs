import test from "node:test";
import assert from "node:assert/strict";
import worker, { kindFromTime, verifyDiscord } from "../src/index.js";

const hex = (u8) => Buffer.from(u8).toString("hex");
const kp = await crypto.subtle.generateKey("Ed25519", true, ["sign", "verify"]);
const PUB = hex(new Uint8Array(await crypto.subtle.exportKey("raw", kp.publicKey)));

async function signed(body, { ts = String(Math.floor(Date.now() / 1000)), tamper = false } = {}) {
  const sig = hex(new Uint8Array(await crypto.subtle.sign("Ed25519", kp.privateKey, new TextEncoder().encode(ts + body))));
  return new Request("https://w.example/interactions", {
    method: "POST", body: tamper ? body + " " : body,
    headers: { "x-signature-ed25519": sig, "x-signature-timestamp": ts },
  });
}
const ENV = { DISCORD_PUBLIC_KEY: PUB, GH_TOKEN: "ghp_x", GH_OWNER: "me", GH_REPO: "repo", GH_WORKFLOW: "report.yml", GH_REF: "main", ALLOWED_USER_IDS: "" };
const ctxOf = () => { const p = []; return { waitUntil: (x) => p.push(x), done: () => Promise.allSettled(p) }; };
function mockFetch(handler) { const calls = []; globalThis.fetch = async (url, init) => { calls.push({ url: String(url), init }); return handler(String(url), init); }; return calls; }
const dash = (extra = {}) => JSON.stringify({ type: 2, application_id: "111", token: "TOK", member: { user: { id: "42" } }, data: { name: "chi_bao" }, ...extra });

test("PING được trả lời khi chữ ký đúng", async () => {
  const r = await worker.fetch(await signed(JSON.stringify({ type: 1 })), ENV, ctxOf());
  assert.equal(r.status, 200); assert.deepEqual(await r.json(), { type: 1 });
});

test("chữ ký sai, thiếu header, timestamp cũ đều bị 401", async () => {
  assert.equal((await worker.fetch(await signed(dash(), { tamper: true }), ENV, ctxOf())).status, 401);
  assert.equal((await worker.fetch(new Request("https://w.example/interactions", { method: "POST", body: "{}" }), ENV, ctxOf())).status, 401);
  assert.equal((await worker.fetch(await signed(dash(), { ts: String(Math.floor(Date.now() / 1000) - 3600) }), ENV, ctxOf())).status, 401);
  assert.equal((await verifyDiscord(await signed("{}"), "zz")).ok, false);
});

test("/chi_bao: trả type 5 ngay và kích hoạt workflow với đúng input", async () => {
  const calls = mockFetch(() => new Response(null, { status: 204 }));
  const ctx = ctxOf();
  const r = await worker.fetch(await signed(dash()), ENV, ctx);
  assert.deepEqual(await r.json(), { type: 5 });
  await ctx.done();
  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, "https://api.github.com/repos/me/repo/actions/workflows/report.yml/dispatches");
  assert.equal(calls[0].init.headers.Authorization, "Bearer ghp_x");
  assert.deepEqual(JSON.parse(calls[0].init.body), { ref: "main", inputs: { kind: "dash", application_id: "111", interaction_token: "TOK" } });
});

test("/chi_bao: dispatch lỗi thì sửa tin nhắn tương tác báo lỗi", async () => {
  const calls = mockFetch((u) => (u.includes("api.github.com") ? new Response("bad", { status: 422 }) : new Response("{}", { status: 200 })));
  const ctx = ctxOf();
  const r = await worker.fetch(await signed(dash()), ENV, ctx);
  assert.deepEqual(await r.json(), { type: 5 });
  await ctx.done();
  const patch = calls.find((c) => c.url.includes("/webhooks/111/TOK/messages/@original"));
  assert.ok(patch && patch.init.method === "PATCH" && JSON.parse(patch.init.body).content.includes("422"));
});

test("/chi_bao: allowlist chặn người lạ, không gọi GitHub", async () => {
  const calls = mockFetch(() => new Response(null, { status: 204 }));
  const ctx = ctxOf();
  const r = await worker.fetch(await signed(dash()), { ...ENV, ALLOWED_USER_IDS: "7, 8" }, ctx);
  const j = await r.json(); await ctx.done();
  assert.equal(j.type, 4); assert.equal(j.data.flags, 64); assert.equal(calls.length, 0);
  const ok = await worker.fetch(await signed(dash()), { ...ENV, ALLOWED_USER_IDS: "7, 42" }, ctxOf());
  assert.equal((await ok.json()).type, 5);
});

test("lệnh lạ và đường dẫn lạ", async () => {
  const r = await worker.fetch(await signed(dash({ data: { name: "khac" } })), ENV, ctxOf());
  assert.equal((await r.json()).type, 4);
  assert.equal((await worker.fetch(new Request("https://w.example/x"), ENV, ctxOf())).status, 404);
  assert.equal((await worker.fetch(new Request("https://w.example/"), ENV, ctxOf())).status, 200);
});

test("kindFromTime: 03:00/07:00/08:00 UTC các ngày làm việc = open/mid/close; cuối tuần và giờ khác = null", () => {
  const at = (iso) => Date.parse(iso);
  assert.equal(kindFromTime(at("2026-10-12T03:00:00Z")), "open");   // thứ Hai 10:00 ICT
  assert.equal(kindFromTime(at("2026-10-12T07:00:00Z")), "mid");
  assert.equal(kindFromTime(at("2026-10-12T08:00:00Z")), "close");
  assert.equal(kindFromTime(at("2026-10-16T03:00:00Z")), "open");   // thứ Sáu
  assert.equal(kindFromTime(at("2026-10-17T03:00:00Z")), null);     // thứ Bảy
  assert.equal(kindFromTime(at("2026-10-18T08:00:00Z")), null);     // Chủ nhật
  assert.equal(kindFromTime(at("2026-10-12T04:00:00Z")), null);
});

test("scheduled: gọi workflow đúng kind, bỏ qua cuối tuần", async () => {
  const calls = mockFetch(() => new Response(null, { status: 204 }));
  for (const [iso, kind] of [["2026-10-13T03:00:00Z", "open"], ["2026-10-13T07:00:00Z", "mid"], ["2026-10-13T08:00:00Z", "close"]]) {
    const ctx = ctxOf(); await worker.scheduled({ scheduledTime: Date.parse(iso) }, ENV, ctx); await ctx.done();
    assert.deepEqual(JSON.parse(calls.at(-1).init.body).inputs, { kind });
  }
  const n = calls.length; const ctx = ctxOf();
  await worker.scheduled({ scheduledTime: Date.parse("2026-10-17T03:00:00Z") }, ENV, ctx); await ctx.done();
  assert.equal(calls.length, n);
});

test("tên cũ /dash vẫn kích hoạt workflow kind=dash", async () => {
  const calls = mockFetch(() => new Response(null, { status: 204 }));
  const ctx = ctxOf();
  const r = await worker.fetch(await signed(dash({ data: { name: "dash" } })), ENV, ctx);
  assert.deepEqual(await r.json(), { type: 5 });
  await ctx.done();
  assert.equal(calls.length, 1);
  assert.equal(JSON.parse(calls[0].init.body).inputs.kind, "dash");
});
