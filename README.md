# Pairs trading với hệ số phòng hộ động: cổ phiếu ngân hàng VN30

Repo này so sánh bốn cách ước lượng hệ số phòng hộ (beta) cho chiến lược pairs trading trên 8 cổ phiếu ngân hàng thuộc VN30: OLS tĩnh, OLS trượt, bộ lọc Kalman và ML-β (học máy dự báo beta). Kết quả nghiên cứu là **không đủ bằng chứng** rằng beta động hơn beta tĩnh; chi tiết và từng con số nằm ở [`docs/research_note.md`](docs/research_note.md). Repo còn có một thẻ khuyến nghị hằng ngày (hôm nay mua/bán mã nào, giá, khối lượng, tỷ trọng), một bot Discord với lệnh tức thời `/chi_bao` và báo cáo tự động lúc 10:00, 14:00, 15:00 giờ Việt Nam. Đây là công cụ nghiên cứu, không phải khuyến nghị đầu tư.

## 1. Cấu trúc repo

| Đường dẫn | Nội dung |
|---|---|
| `src/` | Mã nghiên cứu: dữ liệu, ước lượng beta, tín hiệu, lãi lỗ, so sánh, ML-β; `live.py` là lõi tín hiệu trực tiếp, `recommend.py` biến tín hiệu thành khuyến nghị |
| `notebooks/` | Quy trình nghiên cứu theo thứ tự 01, 02, 04, 05, 07, 08 (notebook 03 và 06 là nhánh thăm dò, ngoài phạm vi chuyên đề) |
| `outputs/real/`, `data_cache/real/` | Kết quả và giá đã đóng băng tại 28/08/2026 (chỉ vài file nhỏ được commit, xem Mục 9) |
| `dashboard/backtest.py`, `dashboard/svg.py` | **Dashboard backtest** (trang riêng, chỉ dùng trên máy, đọc số liệu đã đóng băng) và bộ vẽ biểu đồ SVG |
| `dashboard/backtest_detail.py`, `src/btdetail.py`, `tools/backtest_report.py` | **Dashboard backtest chi tiết** (chỉ dùng trên máy): chọn phương pháp, chỉ số theo giai đoạn, từng lệnh, sụt giảm, lãi lỗ theo tháng, mọi cặp; chạy được với kết quả đóng băng hoặc với dữ liệu mới nhất |
| `dashboard/render.py` | Dựng thẻ khuyến nghị: HTML tương tác (bấm chọn phương pháp, mặc định OLS tĩnh) và ảnh PNG chỉ OLS tĩnh |
| `tools/live_report.py` | Tải giá mới, tính tín hiệu, dựng dashboard, chụp ảnh, gửi Discord |
| `tools/export_research_tables.py` | Lưu ra file các số mà notebook chỉ in ra màn hình |
| `tools/check_research_note.py` | Đối chiếu từng con số của research note với file kết quả |
| `worker/` | Cloudflare Worker: nhận lệnh `/chi_bao`, nhận cron, kích hoạt GitHub Actions |
| `.github/workflows/report.yml` | Workflow tạo và gửi báo cáo |
| `docs/` | `research_note.md` (số liệu nghiên cứu), `dashboard_design_principles.md` (nguyên tắc thẻ khuyến nghị) |
| `tests/` | Test Python (pytest); `worker/test/` có 9 test Node |

## 2. Cách hệ thống chạy

Có hai đường kích hoạt, cùng đi qua một Worker và một workflow.

Báo cáo định kỳ: Cron Trigger của Cloudflare gọi Worker vào 03:00, 07:00 và 08:00 UTC (10:00, 14:00, 15:00 giờ Việt Nam). Worker bỏ thứ Bảy và Chủ nhật, rồi gọi GitHub API để chạy workflow `report.yml` với `kind` là `open`, `mid` hoặc `close`. Workflow tải giá mới, tính tín hiệu của bốn phương pháp cho cặp MBB-STB, dựng thẻ khuyến nghị và gửi vào kênh Discord qua webhook (ảnh và embed chỉ về OLS tĩnh, kèm file HTML tương tác).

Lệnh tức thời `/chi_bao`: bất kỳ lúc nào người dùng muốn xem chỉ báo hiện tại, gõ `/chi_bao` trong server. Discord gửi yêu cầu tới Worker. Worker xác minh chữ ký, trả lời "đang xử lý" trong 3 giây (Discord không chờ lâu hơn), rồi chạy workflow với `kind=dash`. Workflow làm đúng như báo cáo định kỳ (cùng thẻ khuyến nghị, cùng ảnh PNG và file HTML tương tác), nhưng khác ở ba điểm: tiêu đề ghi **LỆNH TỨC THỜI** thay cho tên phiên, tên file kết thúc bằng `_tuc_thoi`, và kết quả được gửi vào chính tin nhắn của lệnh thay vì qua webhook của kênh. Tên cũ `/dash` vẫn được Worker chấp nhận, nhưng `register_commands.mjs` chỉ đăng ký `/chi_bao`. Thường mất khoảng 2 đến 4 phút vì phải cài Chromium và chạy ML-β.

Có **hai dashboard tách biệt**. Thẻ khuyến nghị (bản gửi đi) chỉ nói về **hôm nay**: không có số liệu backtest và không còn các disclaimer nghiên cứu. Dashboard backtest (bản trên máy, không gửi đi) gồm số liệu backtest và mục "Giới hạn và lưu ý" chứa các disclaimer đó; khi dùng trên máy có thể chuyển qua lại giữa hai bản (Mục 4). **OLS tĩnh là phương pháp trọng tâm**: ảnh PNG và embed Discord chỉ nói về OLS tĩnh, vì các phương pháp còn lại (OLS trượt, Kalman, ML-β) chưa chứng minh được hiệu quả hơn. File HTML đính kèm là bản **tương tác**: bấm tab để xem lệnh, giá cắt lỗ, biểu đồ và cảnh báo của từng phương pháp (mặc định mở OLS tĩnh). Phiên chưa đóng cửa chỉ cho giá trị tạm tính, vì chiến lược chỉ chốt tín hiệu theo giá đóng cửa.

## 3. Cài đặt môi trường nghiên cứu

Yêu cầu: Python 3.12. Từ thư mục gốc của repo:

1. Tạo môi trường và cài thư viện: `python -m venv .venv`, kích hoạt, rồi `pip install -r requirements.txt`.
2. Kiểm tra: `pytest -q`. Bộ test mất khoảng 2 phút (có test chạy trình duyệt, xem Mục 4 để cài Chromium).
3. Khoá tải giá: sao chép `.env.example` thành `.env` và điền `DNSE_API_KEY`, `DNSE_API_SECRET` (vnstock 6, nguồn DNSE; `.env` đã nằm trong `.gitignore`). Trên GitHub Actions đặt hai khoá này làm secret cùng tên. Chỉ cần khi tải lại giá.
4. Chế độ dữ liệu nằm trong `mode.txt` (`real` hoặc `synthetic`). Dữ liệu `real` đã có sẵn ở `data_cache/real/`; chỉ tải lại bằng vnstock khi đặt `REFRESH = True` ở notebook 01.
5. Chạy lại nghiên cứu: các notebook 01, 02, 04, 05, 07, 08 theo thứ tự (08 là phân tích mô tả làm sau cùng, cần `pip install nbformat nbclient ipykernel` nếu muốn chạy bằng dòng lệnh). Notebook 05 là nơi duy nhất đọc mẫu ngoài và ghi nhận lần chạy trong `outputs/real/oos_lock.json`; không đổi thiết kế sau khi đã xem kết quả.
6. Lưu các số mà notebook chỉ in ra màn hình, rồi kiểm research note:

```
python tools/export_research_tables.py real
python tools/check_last_session_artifact.py real
python tools/check_research_note.py real
```

## 4. Chạy thẻ khuyến nghị trên máy

Cài thêm các thư viện cho phần live và trình duyệt dùng để chụp ảnh:

```
pip install -r requirements-live.txt
python -m playwright install chromium
```

Dựng thẻ từ bản lưu, không cần mạng, không gửi gì:

```
python tools/live_report.py --kind close --dry-run --no-fetch --capital 100000000 --stop-z 3
```

Lệnh này ghi vào `dashboard/dist/` hai file: `khuyen_nghi_MBB-STB_<ngày>_<loại>.html` (bản tương tác, một file duy nhất, mở bằng double-click, không cần mạng; thêm `#0b`, `#1` hoặc `#3` vào địa chỉ để mở thẳng OLS trượt, Kalman, ML-β; tắt JavaScript thì hiện đủ các phương pháp nối tiếp nhau) và `.png` (ảnh gửi Discord, chỉ OLS tĩnh). Dùng `--focus 0b` (hoặc `1`, `3`) để đổi phương pháp trọng tâm của ảnh và embed. Bỏ `--no-fetch` để tải giá mới từ vnstock. Bỏ `--dry-run` và đặt các biến môi trường ở đầu `tools/live_report.py` để gửi thật. Mất khoảng 1 phút, phần lớn là ML-β.

### Backtest chi tiết từng phương pháp (chỉ trên máy)

Trang `backtest-chi-tiet.html` đi sâu hơn trang Backtest tóm tắt. Mỗi phương pháp (OLS tĩnh, OLS trượt, Kalman, ML-β) có một tab; chọn bằng cách bấm, phím mũi tên, hoặc thêm `#0a`, `#0b`, `#1`, `#3` vào địa chỉ. Mỗi tab gồm: kết luận và bốn ô số; bảng chỉ số theo giai đoạn (toàn bộ, trong mẫu, ngoài mẫu, phiên mới, 60 phiên gần nhất) với Sharpe, lãi lỗ, phí, sụt giảm tối đa, Calmar, số lệnh, tỷ lệ thắng, hệ số lãi lỗ; lãi lỗ cộng dồn; sụt giảm từ đỉnh; lãi lỗ theo tháng; **từng lệnh** (hướng, ngày vào ra, z, số phiên, lãi lỗ gộp, phí, ròng); bảng mọi cặp. Phía dưới có so sánh bốn phương pháp, mục kiểm tra nhất quán với bản đóng băng và mục Giới hạn và lưu ý.

```
python tools/backtest_report.py --no-fetch                    # kết quả đóng băng của chuyên đề: không cần mạng, vài giây
python tools/backtest_report.py                               # tải giá mới, nối phiên mới, chạy lại pipeline (ML-β mất khoảng 30 đến 60 giây)
python tools/backtest_report.py --focus 0b --methods 0a,0b,1  # chọn phương pháp mở sẵn, hoặc chỉ dựng một số phương pháp
python tools/backtest_report.py --pair CTG-MBB --no-ml        # xem cặp khác; bỏ ML-β cho nhanh
```

Hai chế độ dữ liệu. **Không tải giá (`--no-fetch`)**: đọc thẳng file nhánh đóng băng của nghiên cứu, số liệu khớp từng con số với chuyên đề. **Có dữ liệu mới**: nối các phiên sau 28/08/2026 vào chuỗi giá đóng băng (cùng cách với thẻ khuyến nghị), chạy lại đúng các hàm của pipeline (tham số và mô hình ML-β đã khóa, không chọn lại), rồi tách các phiên mới thành giai đoạn "Phiên mới", **nằm ngoài kết quả của chuyên đề**. Kết quả tính lại được đối chiếu với file đóng băng trên các ngày trùng (bỏ 2 phiên cuối vì pipeline ép vị thế về 0 ở phiên cuối dữ liệu); trang ghi rõ khớp hay lệch, và nếu giá lịch sử tải về khác bản đóng băng (nguồn điều chỉnh giá) thì cảnh báo. Không tải được giá (mạng, khóa DNSE sai) thì tự dùng bản đóng băng và ghi lý do trên trang.

Trang này **chỉ dùng trên máy**: ghi vào `dashboard/local/` (từ chối ghi vào `dashboard/dist/`), không có đường gửi Discord, không nằm trong workflow hay Worker (có test kiểm). Lưu ý khi đọc: một phiên mới hay vài lệnh không đủ để kết luận (trang tính sai số chuẩn của Sharpe cho từng độ dài); cột "Số lệnh vào" theo cách đếm của chuyên đề (lệnh đang mở từ trước giai đoạn tính là một lần vào), còn thống kê lệnh tính theo ngày vào nên có thể ít hơn một lệnh.

### Dùng trên máy: chuyển qua lại giữa thẻ khuyến nghị và backtest

```
python tools/export_research_tables.py real      # một lần, nếu thiếu outputs/real/tables
python tools/live_report.py --kind dash --no-fetch --local
```

Lệnh ghi ba file cạnh nhau trong `dashboard/local/`: `khuyen-nghi.html`, `backtest.html` và `backtest-chi-tiet.html` (bản chi tiết dựng từ kết quả đóng băng, không tính lại). Mở một trong ba bằng double-click; thanh nút ở đầu trang ("Khuyến nghị hôm nay", "Backtest" và "Chi tiết từng phương pháp") chuyển qua lại. Bỏ `--no-fetch` để tải giá mới cho thẻ khuyến nghị. Muốn chỉ dựng trang backtest: `python dashboard/backtest.py real --nav --out dashboard/local/backtest.html`. Trang backtest cần `outputs/real/` đầy đủ (chạy notebook 01 đến 08), vì vậy nó **không** chạy trên GitHub Actions và **không** được gửi lên Discord; bản gửi đi không có thanh chuyển trang.

Trang backtest tập trung vào OLS tĩnh (tab mở sẵn), các phương pháp khác ở tab tham khảo. Mỗi phương pháp có: kết luận và bốn ô số, phí làm Sharpe giảm bao nhiêu, Sharpe theo năm, vị trí của Sharpe ngoài mẫu trong phân phối mẫu trong, lãi lỗ tích lũy ngoài mẫu, độ nhạy chi phí. Phía dưới chung cho cả bốn: so sánh với các phương pháp khác, bảng đồng liên kết 28 cặp, và mục **Giới hạn và lưu ý**. Mọi con số lấy từ file kết quả đã đóng băng, không tính lại backtest.

`--capital` (hoặc biến `CAPITAL_VND`) là vốn giả định cho cặp, mặc định 100 triệu đồng. Khối lượng trên thẻ chia vốn này theo hệ số phòng hộ β và làm tròn xuống lô 100 cổ phiếu. `--stop-z` (hoặc biến `STOP_Z`) là ngưỡng cắt lỗ theo z, mặc định 3; đặt 0 để tắt. Trên GitHub, đặt biến Actions `CAPITAL_VND` và `STOP_Z` (Settings, Secrets and variables, Actions, tab Variables) để đổi vốn và ngưỡng cho báo cáo tự động.

Về cắt lỗ: đây là phần **bổ sung của thẻ, không thuộc chiến lược của chuyên đề** (chuyên đề không có cắt lỗ) và hiệu quả chưa được kiểm chứng; thẻ luôn ghi rõ điều này. Mức giá cắt của một chân là giá đóng cửa phiên kế tiếp khiến z chạm ∓3, giải chính xác từ công thức z (cửa sổ 20 phiên gồm cả phiên đó), giả định chân còn lại giữ nguyên giá và dùng α, β của ngày kế; được tính lại mỗi ngày.

## 5. Thiết lập Discord

1. Vào Discord Developer Portal (`https://discord.com/developers/applications`), chọn New Application và đặt tên.
2. Ở General Information, ghi lại **Application ID** và **Public Key**.
3. Ở Bot, chọn Reset Token và ghi lại **Bot Token**. Token này chỉ dùng trên máy bạn để đăng ký lệnh `/chi_bao`: điền vào `DISCORD_BOT_TOKEN` trong file `.env` (cùng `DISCORD_APP_ID` là Application ID ở bước 2 và `DISCORD_GUILD_ID` là ID server của bạn, tùy chọn), không đưa vào Worker, GitHub hay commit lên git. Nếu lộ, vào lại Bot và Reset Token.
4. Ở OAuth2, URL Generator, chọn scope `applications.commands`, mở URL được tạo và thêm ứng dụng vào server của bạn. Không cần quyền bot nào khác.
5. Tạo webhook cho kênh nhận báo cáo: cài đặt kênh, Integrations, Webhooks, New Webhook, Copy Webhook URL. Đây là **DISCORD_WEBHOOK_URL**; coi như mật khẩu.
6. Địa chỉ Interactions Endpoint chỉ có sau khi triển khai Worker; bạn sẽ dán nó vào General Information ở bước 7.5.

## 6. Thiết lập GitHub

1. Đẩy repo lên GitHub (khuyến nghị repo riêng tư). Kiểm tra các file cần cho báo cáo đã được theo dõi: `git ls-files data_cache outputs`.
2. Settings, Secrets and variables, Actions, New repository secret: tạo `DISCORD_WEBHOOK_URL` với giá trị ở bước 5.5, và thêm `DNSE_API_KEY`, `DNSE_API_SECRET` (cùng giá trị với file `.env` trên máy; workflow `report.yml` đọc hai secret này để tải giá bằng vnstock 6).
3. Tạo token cho Worker: Settings của tài khoản, Developer settings, Personal access tokens, Fine-grained tokens. Chọn **Only select repositories** và chọn repo này, quyền **Actions: Read and write** (Metadata đọc được tự thêm), hạn dùng tối đa 1 năm. Ghi lại token (**GH_TOKEN**); nhớ gia hạn trước khi hết hạn, nếu không báo cáo sẽ dừng.
4. Sau khi triển khai Worker, vào tab Actions, chọn workflow `report`, Run workflow, `kind = close` để thử tay.

## 7. Thiết lập Cloudflare Worker

Yêu cầu: Node 20 trở lên, tài khoản Cloudflare (gói miễn phí đủ dùng).

1. `cd worker && npm install`.
2. Mở `wrangler.toml`, đổi `GH_OWNER` thành tên tài khoản GitHub của bạn. Tùy chọn: điền `ALLOWED_USER_IDS` (ID Discord, ngăn cách bằng dấu phẩy) để chỉ những người đó dùng được `/chi_bao`; để trống thì ai trong server cũng dùng được, và mỗi lần dùng tốn một lượt chạy Actions.
3. `npx wrangler login`, rồi đặt hai secret: `npx wrangler secret put DISCORD_PUBLIC_KEY` (Public Key ở bước 5.2) và `npx wrangler secret put GH_TOKEN` (bước 6.3).
4. `npx wrangler deploy`. Lệnh in ra địa chỉ dạng `https://pairs-dash-bot.<tài khoản>.workers.dev`. Trong dashboard Cloudflare, mục Triggers của Worker phải hiện 3 cron: `0 3 * * *`, `0 7 * * *`, `0 8 * * *`.
5. Quay lại Developer Portal, General Information, dán `https://<địa chỉ Worker>/interactions` vào Interactions Endpoint URL rồi Save. Discord gửi một yêu cầu kiểm tra chữ ký; nếu báo lỗi, xem Mục 10.
6. Đăng ký lệnh (một lần): điền `DISCORD_APP_ID`, `DISCORD_BOT_TOKEN` và (tùy chọn) `DISCORD_GUILD_ID` vào file `.env` ở thư mục gốc (mẫu ở `.env.example`), rồi trong thư mục `worker/` chạy `node register_commands.mjs` (hoặc `npm run register`). Script tự đọc `../.env`; biến môi trường đặt sẵn được ưu tiên. Có `DISCORD_GUILD_ID` thì lệnh có hiệu lực ngay trong server đó; bỏ đi thì là lệnh toàn cầu và có thể mất tới khoảng 1 giờ. Script thay toàn bộ danh sách lệnh của ứng dụng, nên lệnh `/dash` cũ sẽ bị gỡ.
7. Thử: gõ `/chi_bao` trong server. Bạn sẽ thấy "đang suy nghĩ", sau vài phút là thẻ khuyến nghị (ảnh và file HTML). Thử cron cục bộ: `npx wrangler dev --test-scheduled`, rồi gọi `curl "http://localhost:8787/__scheduled?cron=0+3+*+*+*"` (chỉ kích hoạt workflow thật nếu `GH_TOKEN` được đặt trong `.dev.vars`; không commit file này).

Cron chạy theo UTC và Worker bỏ cuối tuần theo giờ Việt Nam, nên không phụ thuộc cách Cloudflare đánh số thứ trong tuần. Ngày lễ không được loại trừ: nếu không có phiên, báo cáo ghi rõ "chưa có giá phiên hôm nay" và dùng phiên gần nhất.

Biến môi trường mà workflow dùng (đã được cấu hình sẵn trong `report.yml`, bạn chỉ cần tạo secret ở Mục 6): `DISCORD_WEBHOOK_URL` cho báo cáo định kỳ; `DISCORD_APPLICATION_ID` và `DISCORD_INTERACTION_TOKEN` cho `/chi_bao` do Worker truyền vào (không phải Bot Token; Bot Token không bao giờ vào GitHub).

## 8. Báo cáo gồm những gì

Mỗi tin nhắn có một embed về **OLS tĩnh**, ảnh thẻ OLS tĩnh hiển thị ngay trong embed, và file HTML tương tác đính kèm. Thẻ OLS tĩnh gồm: nhãn trạng thái (TẠM TÍNH, ĐÃ CHỐT hoặc PHIÊN TRƯỚC); kết luận hôm nay (ví dụ "VÀO LỆNH: MUA MBB · BÁN KHỐNG STB", "ĐANG GIỮ VỊ THẾ", "CẮT LỖ"); giá hai mã; z-score; bảng chân lệnh (mua hoặc bán mã nào, giá, khối lượng, giá trị, tỷ trọng, **giá cắt lỗ**, giá vào và lãi lỗ nếu đang giữ); một biểu đồ z-score 60 phiên có đường cắt lỗ ∓3; các cảnh báo. Trong file HTML tương tác, thanh tab ở đầu trang cho thấy trạng thái của cả bốn phương pháp và bấm vào là chuyển sang phương pháp đó, kèm một dòng nhắc rằng ba phương pháp còn lại chưa chứng minh được hiệu quả hơn nên chỉ để tham khảo.

Chân bán của một cặp là bán khống nên được đánh dấu `*`: chỉ áp dụng nếu bạn đang nắm mã đó, nếu không thì chỉ thực hiện chân mua. Giá cắt lỗ của chân mua: cắt nếu giá ≤ mức đó; của chân bán khống: cắt nếu giá ≥ mức đó (kèm % so với giá hiện tại). Nếu z đã vượt ∓3 ngay khi có tín hiệu thì thẻ ghi KHÔNG VÀO LỆNH; nếu vượt khi đang giữ thì ghi CẮT LỖ (đóng toàn bộ); các ngày sau trong cùng chu kỳ ghi ĐÃ CẮT LỖ (đứng ngoài đến khi z về 0) để không lặp cảnh báo. Nguyên tắc thiết kế ở `docs/dashboard_design_principles.md`.

**Disclaimer đã chuyển sang dashboard backtest:** chưa qua kiểm định đồng liên kết, beta động chưa hơn beta tĩnh, phí bào mòn Sharpe, mẫu ngoài ngắn và ít lệnh, ngưỡng đổi sau khi xem mẫu ngoài, cắt lỗ chưa kiểm chứng, bán khống chưa khả thi, phí và khả năng thực thi là giả định, thiên lệch sống sót. **Vẫn giữ trên thẻ gửi đi**, vì chúng ảnh hưởng trực tiếp đến việc thực hiện lệnh hôm nay: nhãn và cảnh báo trạng thái dữ liệu (tạm tính, không tải được giá mới, dữ liệu cũ, lịch sử giá bị điều chỉnh, bỏ phiên thiếu mã, chưa có giá hôm nay), một dòng ngắn về chân bán khống (`*`), một dòng ngắn rằng cắt lỗ là bổ sung chưa kiểm chứng, và dòng "không phải khuyến nghị đầu tư" kèm con trỏ tới dashboard backtest.

| Giờ (ICT) | `kind` | Ý nghĩa |
|---|---|---|
| 10:00 | `open` | Vị thế mang từ phiên trước; có giá đầu phiên thì tạm tính |
| 14:00 | `mid` | Z-score và lệnh hôm nay tạm tính theo giá giữa phiên |
| 15:00 | `close` | Tín hiệu chốt theo giá đóng cửa |
| theo yêu cầu (`/chi_bao`) | `dash` | Lệnh tức thời: ảnh chụp tại thời điểm gõ lệnh, tiêu đề LỆNH TỨC THỜI |

## 9. Dữ liệu cần có trong git

Workflow chạy trên bản checkout sạch nên cần vài file nhỏ mà `.gitignore` mặc định bỏ qua; `.gitignore` đã được chỉnh để theo dõi đúng các file sau: `data_cache/real/close.csv.gz`, `outputs/real/{coint_table.csv, beta_space.json, ml_beta_choice.json, main_pair.json, declared_params.json}`. Phần còn lại của `outputs/real/` không cần đưa lên. Đã thử mô phỏng bằng cách chép riêng các file được theo dõi vào thư mục sạch và chạy báo cáo thành công.

Nếu bạn đổi nguồn giá (ví dụ từ KBS sang DNSE) rồi chạy lại notebook 01 đến 05, phải commit lại các file trên vì chúng thay đổi theo dữ liệu mới (cặp chính có thể đổi); nếu để lẫn bản cũ và bản mới, báo cáo hằng ngày sẽ hiện banner giá lịch sử không khớp bản đóng băng.

Chuỗi giá đóng băng không bị ghi đè. Các phiên mới chỉ được ghép vào khi có đủ giá của cả 8 mã; giá lịch sử tải lại được so với bản đóng băng, và nếu nguồn đã điều chỉnh giá quá khứ (cổ tức, chia tách) thì banner cảnh báo vì các kết quả mẫu trong đã khóa không còn khớp.

## 10. Xử lý sự cố

| Hiện tượng | Nguyên nhân thường gặp | Cách xử lý |
|---|---|---|
| Discord không lưu được Interactions Endpoint URL | Sai `DISCORD_PUBLIC_KEY`, hoặc URL thiếu `/interactions` | Đặt lại secret bằng đúng Public Key của ứng dụng; xem `npx wrangler tail` |
| `/chi_bao` báo "ứng dụng không phản hồi" | Worker lỗi hoặc chậm hơn 3 giây | `npx wrangler tail`, xem lỗi |
| `/chi_bao` báo "Không kích hoạt được lệnh tức thời (GitHub dispatch 422...)" | `GH_TOKEN` thiếu quyền Actions, sai `GH_OWNER` hoặc `GH_REPO`, hoặc workflow không có ở nhánh `GH_REF` | Kiểm tra quyền token và `wrangler.toml` |
| Báo cáo định kỳ không tới | Token hết hạn; cron chưa hiện ở Triggers; webhook bị xóa | Xem tab Actions có lượt chạy không; tạo lại token hoặc webhook |
| Tin nhắn "Báo cáo ... thất bại" | Lỗi trong workflow | Mở log lượt chạy trong tab Actions |
| Banner "Không tải được giá mới" | vnstock bị giới hạn hoặc chặn từ máy chủ GitHub, hoặc đổi API | Báo cáo vẫn chạy bằng bản lưu; xem Mục 11 |
| Banner "Lịch sử giá khác bản đóng băng" | Nguồn điều chỉnh giá quá khứ | Xem độ lệch trong banner; cân nhắc đóng băng lại toàn bộ nghiên cứu |
| Lỗi khi chụp ảnh trên máy | Chromium chưa cài | `python -m playwright install chromium` |

## 11. Điều chưa được kiểm chứng

Các phần sau đã được kiểm thử bằng test tự động hoặc mô phỏng, nhưng **chưa chạy thật** với dịch vụ bên ngoài, vì môi trường phát triển không có truy cập tới chúng. Hãy thử từng cái một sau khi triển khai.

1. **vnstock từ máy chủ GitHub.** Việc tải giá được kiểm bằng hàm tải giả. Chưa biết nguồn DNSE có chặn hoặc giới hạn địa chỉ của runner GitHub hay không, và cần thêm secret DNSE_API_KEY, DNSE_API_SECRET trong Settings của repo. Nếu thất bại, báo cáo tự dùng bản lưu và nói rõ trong banner.
2. **Giá trong phiên.** Chưa biết lúc 10:00 và 14:00 nguồn có trả về nến của ngày hôm nay hay không. Nếu không có, báo cáo ghi "chưa có giá phiên hôm nay đủ cho mọi mã" thay vì tạm tính.
3. **Cloudflare và Discord thật.** Worker được kiểm bằng 9 test với chữ ký Ed25519 thật và `fetch` giả; chưa gọi tới Discord, GitHub hay Cloudflare thật. Việc gửi tin nhắn được kiểm bằng một máy chủ giả nhận đúng định dạng nhiều phần (embed cùng tệp đính kèm), không phải Discord thật. Workflow đã qua `actionlint`.
4. **Độ trễ.** Cron của Cloudflare và hàng đợi của GitHub Actions có thể trễ vài phút, nên báo cáo "10:00" có thể tới lúc 10:02 đến 10:10 và lệnh `/chi_bao` mất vài phút. Ước tính hạn mức: mỗi lượt khoảng 3 đến 5 phút, ba lượt mỗi ngày làm việc, tức khoảng 200 đến 330 phút mỗi tháng; hãy đối chiếu với hạn mức Actions của gói bạn đang dùng.
5. **Phông chữ.** Dashboard dùng phông hệ thống (không nhúng webfont); ảnh chụp trên runner Ubuntu dùng phông có sẵn trong Chromium và có thể khác ảnh trên máy bạn.

## 12. Hạn chế của nghiên cứu (tóm tắt)

Chỉ một cặp minh họa và 162 phiên mẫu ngoài; 0/28 cặp qua kiểm định đa kiểm định; quy tắc vào lệnh (2) và ra lệnh (0) được chọn sau khi đã xem mẫu ngoài; mức phí 0,23% là giả định chưa có nguồn; chưa xác minh quy tắc T+ và việc bán khống. Pipeline nghiên cứu ép vị thế về 0 ở phiên cuối của dữ liệu; ảnh hưởng đã được định lượng (nhỏ) và các con số của chuyên đề giữ nguyên. Chi tiết ở `docs/research_note.md`, Mục 5.

## 13. Kiểm thử

```
pytest -q                 # 131 test: nghiên cứu (31), tín hiệu live (8), báo cáo (8), khuyến nghị (12), thẻ HTML tương tác và PNG (15), cắt lỗ (20), so sánh mẫu trong và ngoài (11), dashboard backtest (15), backtest chi tiết (11)
cd worker && npm test     # 9 test Worker
python tools/check_research_note.py real    # từng con số của research note
```

Các test mới kiểm: công thức cắt lỗ so với hàm z thật và trên giá thật (giá cắt đưa pipeline về đúng ∓3), các trạng thái cắt lỗ, công cụ của notebook 08 (sai số chuẩn, cửa sổ trượt, khối không chồng lấn), logic hành động (vào lệnh, đang giữ, đóng vị thế, không có lệnh), khối lượng theo lô và theo β, cảnh báo tính từ dữ liệu, bản gửi đi không chứa số liệu backtest, HTML tĩnh không script và không tài nguyên ngoài, chống chèn mã qua văn bản, độ tương phản, không cuộn ngang ở 1048px và 390px, giới hạn embed Discord, và chạy trọn quy trình với một máy chủ Discord giả. `tools/run_tests.py` chỉ chạy được các test không dùng fixture; hãy dùng pytest.

## 14. Tuyên bố

Đây là dự án nghiên cứu học thuật. Không phải khuyến nghị đầu tư, và kết quả quá khứ (kể cả mô phỏng) không bảo đảm kết quả tương lai.

## 15. Ghi chú vận hành nghiên cứu

Các ghi chú dưới đây được giữ từ bản README cũ và cập nhật cho khớp trạng thái hiện tại.

### 15.1. Các notebook

| Notebook | Làm gì | Đầu ra chính |
|---|---|---|
| `01_data_cointegration` | Tải vnstock, kiểm tra ô trống, loại mọi mã có ô trống, kiểm tra nhảy giá (trần 7%, cờ 7,5%), Engle-Granger cho mọi cặp (mẫu trong), chọn cặp chính, khóa tham số | `coint_table.csv`, `main_pair.json`, `declared_params.json` |
| `02_ols_vs_kalman` | Chọn không gian beta (mức giá hay thay đổi giá), bảng 2×2 cách cũ so với nhân quả, các nhánh OLS tĩnh, OLS trượt, Kalman | `beta_space.json`, `branch_{0a,0b,1}` |
| `04_ml_direct_beta` | Bước kiểm tra mức cải thiện tối đa (oracle), Purged K-fold, cuốn chiếu về phía trước, nhánh ML-β | `branch_3`, `ml_beta_choice.json` |
| `05_compare_methods` | Chạm mẫu ngoài một lần: lớp 1, lớp 2, Sharpe và MDD, chân mua, độ nhạy, kết luận tự động | `tables/`, `figures/`, `final_conclusion.json` |
| `07_threshold_optimization` | Thử tối ưu ngưỡng vào lệnh cho cặp chính chỉ trên mẫu trong (vùng phẳng, Reality Check, cuốn chiếu theo năm) | `threshold_*.csv`, `threshold_choice.json` |
| `08_is_vs_oos_sharpe` | **Làm sau khi đã xem mẫu ngoài, chỉ mô tả:** vì sao Sharpe mẫu trong âm mà mẫu ngoài dương (theo năm, phân phối cửa sổ 162 phiên, sai số chuẩn) | `tables/is_vs_oos_sharpe.json`, `tables/yearly_sharpe_main_pair.csv` |

Notebook 03 và 06 là các nhánh thăm dò ngoài phạm vi chuyên đề. Chỉ notebook 05 đọc kết quả mẫu ngoài để so sánh; các notebook 01 đến 04 chỉ in số liệu mẫu trong (file nhánh có cả mẫu ngoài để notebook 05 đọc). Notebook 08 đọc mẫu ngoài **sau đó**, chỉ để mô tả; nó ghi việc đọc này vào `oos_lock.json` (khóa `post_hoc_reads`) và không được dùng để đổi bất kỳ lựa chọn nào.

### 15.2. Chạy thêm nhóm ngành khác

Mỗi `mode` là một nhóm mã (`src/studies.py`; các nhóm phải rời nhau): `real` (ngân hàng, bản của chuyên đề), `real_sec`, `real_re`, `real_mat`, `real_energy`, `real_cons`; chế độ mẫu: `synthetic`, `synth_stable`, `synth_drift`. Mỗi chế độ có thư mục riêng (`data_cache/<mode>/`, `outputs/<mode>/`) nên chạy chế độ khác không đè kết quả thật.

```
python tools/run_study.py real_sec real_re        # chạy 01 đến 05 cho từng nhóm
python tools/run_study.py real_sec --from 4       # chạy lại từ notebook 04
```

Quy tắc loại mã có ô trống áp dụng riêng cho từng nhóm, nên nhóm ít thanh khoản có thể mất nhiều mã. Dashboard và báo cáo trực tiếp hiện chỉ dành cho `real`.

### 15.3. Đổi tham số khai báo trước thì phải chạy lại từ notebook 01

Tham số trong `src/config.py` bị khóa bởi notebook 01 (`declared_params.json`); notebook 02 trở đi dừng nếu thấy tham số khác. Ngưỡng hiện tại là `ENTRY_Z = 2.0`, `EXIT_Z = 0.0`. Thiết kế đầu dùng 1,5 và 0,5; thay đổi diễn ra sau khi đã xem mẫu ngoài và phải được nêu trong mọi báo cáo. Khi cần chạy lại: sao lưu `outputs/real` sang một thư mục khác để làm độ nhạy, xóa `outputs/real` nhưng giữ `data_cache/real/close_raw.*` để khỏi tải lại vnstock, rồi chạy 01 đến 05. Muốn tải lại giá từ nguồn mới (DNSE): xóa cả `data_cache/real/close_raw.*` và `data_cache/real/close.*`, điền `.env`, đặt `REFRESH = True` ở notebook 01 (nhớ cài `vnstock>=6` vào đúng môi trường của kernel). Nếu chạy lại notebook 05, lần chạy được ghi vào `oos_lock.json` và phải được nêu rõ.

### 15.4. Dữ liệu: ô trống và nhảy giá

Notebook 01 phân biệt ô trống ở đầu chuỗi, giữa chuỗi và cuối chuỗi, kiểm tra thêm `inf` và giá không dương. Mã nào có dù chỉ một ô trống trên lịch chung (hợp các ngày giao dịch của mọi mã) bị loại khỏi mọi nhánh; không bù, không lấp (danh sách ở `outputs/<mode>/dropped_tickers.csv`). Bảng `jump_table` liệt kê ngày có biến động trên 7% (trần hoặc sàn HOSE) và gắn cờ `over_limit` ở 7,5% (nghi lỗi hoặc chưa điều chỉnh chia tách); đặt `STOP_ON_JUMPS = True` để bắt buộc xử lý trước khi chạy tiếp.

### 15.5. Khác với kế hoạch v2

Ba điểm: (1) loại mọi mã có ô trống thay cho quy tắc "dưới 1.000 phiên mẫu trong" và thay cho việc lọc độ phủ 95% hay bù từ nguồn khác; (2) Kalman chuẩn hóa theo mức giá mẫu trong với R bằng phương sai phần dư OLS (kế hoạch ghi R = 1 theo đơn vị giá, không bất biến theo thang giá); (3) kiểm định Sharpe lớp 2 dùng xấp xỉ delta kết hợp HAC của Ledoit và Wolf (2008), không phải bootstrap studentized của bài gốc. ML chỉ được dùng khi bước oracle qua và mô hình thắng mốc đối chứng với khoảng tin cậy theo mã không chứa 0; nếu không, ML-β trùng OLS trượt (ghi trong `_meta.json`) và đó là kết quả âm tính hợp lệ.
