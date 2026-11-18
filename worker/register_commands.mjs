// Đăng ký lệnh /chi_bao (lệnh tức thời). Chạy một lần (hoặc khi đổi mô tả):
//   node register_commands.mjs
// Đọc DISCORD_APP_ID, DISCORD_BOT_TOKEN và (tùy chọn) DISCORD_GUILD_ID từ biến môi trường hoặc từ file .env ở thư mục gốc repo
// (biến môi trường có sẵn được ưu tiên). Có DISCORD_GUILD_ID: lệnh chỉ trong server đó và có hiệu lực ngay.
// Không có: lệnh toàn cầu, có thể mất tới ~1 giờ.
// Lưu ý: PUT thay toàn bộ danh sách lệnh của ứng dụng, nên lệnh /dash cũ (nếu có) sẽ bị gỡ.
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const envFile = fileURLToPath(new URL("../.env", import.meta.url));
if (existsSync(envFile)) {
  for (const line of readFileSync(envFile, "utf8").split(/\r?\n/)) {
    const m = line.match(/^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$/);
    if (!m || line.trim().startsWith("#")) continue;
    const v = m[2].replace(/^(["'])(.*)\1$/, "$2");
    if (v && process.env[m[1]] === undefined) process.env[m[1]] = v;
  }
}
const { DISCORD_APP_ID: app, DISCORD_BOT_TOKEN: token, DISCORD_GUILD_ID: guild } = process.env;
if (!app || !token) { console.error("Thiếu DISCORD_APP_ID hoặc DISCORD_BOT_TOKEN (điền vào file .env, xem .env.example)"); process.exit(1); }
export const commands = [{ name: "chi_bao", description: "Xem chỉ báo pairs trading MBB-STB ngay lúc này (lệnh tức thời)", type: 1 }];
const url = `https://discord.com/api/v10/applications/${app}/${guild ? `guilds/${guild}/` : ""}commands`;
const res = await fetch(url, { method: "PUT", headers: { Authorization: `Bot ${token}`, "Content-Type": "application/json" }, body: JSON.stringify(commands) });
console.log(res.status, res.ok ? "đã đăng ký /chi_bao" : await res.text());
process.exit(res.ok ? 0 : 1);
