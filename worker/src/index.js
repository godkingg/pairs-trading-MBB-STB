/**
 * Cloudflare Worker: cầu nối giữa Discord / Cron và GitHub Actions.
 *
 *  - POST /interactions : Discord gọi khi gõ /chi_bao (lệnh tức thời; tên cũ /dash vẫn được chấp nhận). Xác minh chữ ký Ed25519,
 *                         trả "đang xử lý" (type 5) trong 3 giây, rồi kích hoạt workflow `kind=dash`. Workflow tự gửi kết quả
 *                         (ảnh PNG và file HTML như báo cáo định kỳ) vào chính tương tác đó.
 *  - scheduled          : Cron Trigger (UTC). 03:00, 07:00, 08:00 UTC = 10:00, 14:00, 15:00 giờ Việt Nam (ICT, UTC+7, không đổi giờ).
 *                         Cron chạy mỗi ngày; Worker bỏ thứ Bảy/Chủ nhật theo giờ ICT. Ngày lễ: workflow tự báo "chưa có giá phiên hôm nay".
 *
 * Secrets: DISCORD_PUBLIC_KEY, GH_TOKEN (fine-grained PAT: Actions = Read and write, chỉ cho repo này).
 * Vars   : GH_OWNER, GH_REPO, GH_WORKFLOW, GH_REF, ALLOWED_USER_IDS (tùy chọn, ngăn cách bằng dấu phẩy).
 */

const ICT_OFFSET_MS = 7 * 3600 * 1000;
const MAX_SKEW_S = 300; // từ chối yêu cầu có timestamp lệch quá 5 phút (chống phát lại)
const KIND_BY_ICT_HOUR = { 10: "open", 14: "mid", 15: "close" };
export const INSTANT_COMMANDS = new Set(["chi_bao", "dash"]); // "dash" là tên cũ, giữ để lệnh đã đăng ký trước đó vẫn chạy

/** Loại báo cáo cho một thời điểm cron (ms epoch), hoặc null nếu cuối tuần / giờ không có lịch. */
export function kindFromTime(ms) {
  const d = new Date(ms + ICT_OFFSET_MS); // đọc bằng getUTC* để được giờ ICT
  const dow = d.getUTCDay();
  if (dow === 0 || dow === 6) return null;
  return KIND_BY_ICT_HOUR[d.getUTCHours()] ?? null;
}

const hexToBytes = (hex) => {
  if (!/^[0-9a-fA-F]*$/.test(hex) || hex.length % 2) throw new Error("hex không hợp lệ");
  return Uint8Array.from(hex.match(/../g) ?? [], (h) => parseInt(h, 16));
};

async function importKey(publicKeyHex) {
  const raw = hexToBytes(publicKeyHex);
  try {
    return await crypto.subtle.importKey("raw", raw, { name: "Ed25519" }, false, ["verify"]);
  } catch {
    // runtime cũ của Workers dùng tên NODE-ED25519
    return crypto.subtle.importKey("raw", raw, { name: "NODE-ED25519", namedCurve: "NODE-ED25519" }, false, ["verify"]);
  }
}

/** Trả { ok, body }. body là text gốc (phải verify trước khi parse). */
export async function verifyDiscord(request, publicKeyHex, nowS = Date.now() / 1000) {
  const sig = request.headers.get("x-signature-ed25519");
  const ts = request.headers.get("x-signature-timestamp");
  const body = await request.text();
  if (!sig || !ts || !publicKeyHex) return { ok: false, body };
  if (!Number.isFinite(+ts) || Math.abs(nowS - +ts) > MAX_SKEW_S) return { ok: false, body };
  try {
    const key = await importKey(publicKeyHex);
    const algo = key.algorithm.name === "Ed25519" ? "Ed25519" : key.algorithm;
    const ok = await crypto.subtle.verify(algo, key, hexToBytes(sig), new TextEncoder().encode(ts + body));
    return { ok, body };
  } catch {
    return { ok: false, body };
  }
}

/** Kích hoạt workflow_dispatch. Ném lỗi nếu GitHub không trả 204. */
export async function dispatchWorkflow(env, inputs) {
  const url = `https://api.github.com/repos/${env.GH_OWNER}/${env.GH_REPO}/actions/workflows/${env.GH_WORKFLOW || "report.yml"}/dispatches`;
  const res = await fetch(url, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${env.GH_TOKEN}`,
      Accept: "application/vnd.github+json",
      "X-GitHub-Api-Version": "2022-11-28",
      "User-Agent": "pairs-dash-bot",
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ ref: env.GH_REF || "main", inputs }),
  });
  if (res.status !== 204) throw new Error(`GitHub dispatch ${res.status}: ${(await res.text()).slice(0, 200)}`);
}

async function editOriginal(applicationId, token, content) {
  await fetch(`https://discord.com/api/v10/webhooks/${applicationId}/${token}/messages/@original`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ content }),
  });
}

const json = (obj, status = 200) => new Response(JSON.stringify(obj), { status, headers: { "Content-Type": "application/json" } });
const allowed = (env, userId) => {
  const list = (env.ALLOWED_USER_IDS || "").split(",").map((s) => s.trim()).filter(Boolean);
  return list.length === 0 || list.includes(userId);
};

async function handleInteraction(request, env, ctx) {
  const { ok, body } = await verifyDiscord(request, env.DISCORD_PUBLIC_KEY);
  if (!ok) return new Response("chữ ký không hợp lệ", { status: 401 });
  const it = JSON.parse(body);
  if (it.type === 1) return json({ type: 1 }); // PING
  if (it.type === 2 && INSTANT_COMMANDS.has(it.data?.name)) {
    const userId = it.member?.user?.id ?? it.user?.id ?? "";
    if (!allowed(env, userId)) return json({ type: 4, data: { content: "Bạn không có quyền dùng lệnh này.", flags: 64 } });
    ctx.waitUntil(
      dispatchWorkflow(env, { kind: "dash", application_id: String(it.application_id), interaction_token: String(it.token) }).catch((e) =>
        editOriginal(it.application_id, it.token, `⚠ Không kích hoạt được lệnh tức thời (${String(e.message).slice(0, 80)}).`)),
    );
    return json({ type: 5 }); // DEFERRED_CHANNEL_MESSAGE_WITH_SOURCE: Discord hiện "đang suy nghĩ"
  }
  return json({ type: 4, data: { content: "Lệnh không được hỗ trợ.", flags: 64 } });
}

export default {
  async fetch(request, env, ctx) {
    const { pathname } = new URL(request.url);
    if (request.method === "POST" && pathname === "/interactions") return handleInteraction(request, env, ctx);
    if (request.method === "GET" && pathname === "/") return new Response("pairs-dash-bot ok");
    return new Response("not found", { status: 404 });
  },

  async scheduled(event, env, ctx) {
    const kind = kindFromTime(event.scheduledTime);
    if (!kind) return;
    ctx.waitUntil(dispatchWorkflow(env, { kind }));
  },
};
