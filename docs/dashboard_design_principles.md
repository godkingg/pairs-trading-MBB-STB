# Nguyên tắc thiết kế: thẻ khuyến nghị và dashboard backtest

Bản trước của dashboard có ba trang (Terminal, Backtest, Mô hình) với nhiều biểu đồ và số liệu; người dùng phản hồi là quá khó đọc, và thứ họ cần mỗi ngày chỉ là **hôm nay làm gì**. Bản này thay thế toàn bộ bằng **một thẻ duy nhất**, theo tinh thần báo cáo mẫu `momentum-alpha-vn30` (một trang dọc, chữ lớn, bảng lệnh ở đầu, cảnh báo ở cuối). Có **hai dashboard tách biệt**: thẻ khuyến nghị (gửi đi; `src/recommend.py`, `dashboard/render.py`) và dashboard backtest (chỉ trên máy; `dashboard/backtest.py`, `dashboard/svg.py`). Phần dưới nói về thẻ khuyến nghị trừ khi ghi rõ; dashboard backtest ở Mục 7.

## 1. Thay đổi so với bản trước

| Bản trước | Bản này | Lý do |
|---|---|---|
| 3 trang, Chart.js, 6 biểu đồ, 8 bảng | 1 trang, 1 biểu đồ (SVG), bảng lệnh | Đọc được trong 10 giây |
| Sharpe, MDD, p-value, kết quả backtest | **Không có** số liệu backtest trong bản gửi đi | Người dùng cần hành động, không cần bằng chứng nghiên cứu mỗi ngày; số liệu nằm ở `docs/research_note.md` |
| Trạng thái "LONG/SHORT SPREAD" | Lệnh cụ thể: MUA/BÁN mã nào, giá, khối lượng, giá trị, tỷ trọng | Trả lời trực tiếp "nay mua/bán gì" |
| JavaScript và file embed | Một file HTML: CSS, SVG và một đoạn JS nhỏ (chỉ để chuyển tab) nội tuyến; tắt JS thì hiện đủ các phương pháp | Không thể "trắng trang", mở được mọi nơi, gửi Discord nhẹ |
| Bốn phương pháp ngang hàng | **OLS tĩnh là trọng tâm**: ảnh PNG và embed chỉ về OLS tĩnh; file HTML tương tác cho bấm chọn các phương pháp khác (chỉ để tham khảo) | Các phương pháp khác chưa chứng minh được hiệu quả hơn; đưa cả bốn vào ảnh chỉ gây rối |
| Bảng màu riêng | Bảng màu của báo cáo mẫu (MUA xanh, BÁN đỏ) | Đồng nhất với dự án khác của người dùng |

Vẫn giữ từ nguyên tắc cũ: trung thực trước, cảnh báo không giấu, tạm tính phải ghi rõ, chạy offline, câu chữ tính từ dữ liệu (không gõ cứng), không dùng màu làm tín hiệu duy nhất, độ tương phản chữ từ 4,5:1.

## 2. Hai dạng thẻ

- **PNG và embed Discord**: trang tĩnh chỉ về phương pháp trọng tâm (mặc định OLS tĩnh, đổi bằng `--focus`), không tab, không JS.
- **HTML đính kèm (tương tác)**: cùng nội dung, thêm thanh tab chọn phương pháp. Mở sẵn phương pháp trọng tâm; mỗi tab hiện trạng thái (VÀO LỆNH, ĐANG GIỮ...) để thấy cả bốn phương pháp cùng lúc mà không cần bấm; bấm hoặc dùng phím mũi tên để chuyển; thêm `#0b`, `#1`, `#3` vào địa chỉ để mở thẳng. Bên dưới tab có một dòng nhắc: phương pháp trọng tâm là trọng tâm, các phương pháp còn lại chưa chứng minh được hiệu quả hơn nên chỉ để tham khảo, và bản thân phương pháp trọng tâm cũng chưa được kiểm chứng đầy đủ. Tắt JavaScript thì mọi phương pháp hiện nối tiếp nhau và thanh tab ẩn đi.

## 3. Bố cục (từ trên xuống, trong mỗi phương pháp)

1. **Tiêu đề** (cặp, loại báo cáo, phiên, giờ cập nhật) và **nhãn trạng thái**: TẠM TÍNH (cam), ĐÃ CHỐT (xanh), PHIÊN TRƯỚC (xám, khi chưa có giá hôm nay).
2. **Câu kết luận hôm nay** (chữ lớn, viền màu theo tính chất): "1/4 phương pháp báo LỆNH MỚI: MUA MBB · BÁN KHỐNG STB", "KHÔNG CÓ LỆNH MỚI", "KHÔNG CÓ LỆNH"...
3. **Bốn ô số**: giá hai mã (kèm % so với phiên trước), số phương pháp có vị thế, vốn giả định.
4. **Lệnh theo từng phương pháp**: mỗi phương pháp một khối, có nhãn VÀO LỆNH / ĐANG GIỮ / ĐÓNG VỊ THẾ / CẮT LỖ / ĐÃ CẮT LỖ / KHÔNG VÀO LỆNH / KHÔNG CÓ LỆNH, z-score, β, và bảng chân lệnh gồm Hành động, Mã, Giá, Khối lượng, Giá trị, Tỷ trọng, Giá cắt lỗ, Giá vào, Lãi/lỗ chân. Dòng cuối mỗi khối là lý do bằng lời.
5. **Một biểu đồ cho mỗi phương pháp**: z-score 60 phiên của các phương pháp, đường ±ngưỡng vào, đường ∓cắt lỗ (đỏ) và 0, nhãn giá trị cuối, trục đối xứng (tối thiểu ±3).
6. **Cảnh báo** (cam) và **ghi chú giả định** (xám) ở cuối.

## 4. Quy ước nội dung

- **Hành động**: MUA (xanh), BÁN (đỏ). Chân bán của một cặp là **bán khống**, ghi "BÁN KHỐNG*" hoặc "MUA LẠI*" kèm cảnh báo: thị trường chưa cho bán khống phổ biến, chỉ áp dụng nếu bạn đang nắm mã đó; nếu không, chỉ thực hiện chân MUA. Chân MUA luôn đứng trước.
- **Khối lượng**: chia vốn gộp theo β (giá trị chân Y : |β|·X), làm tròn xuống lô 100 cổ phiếu; vốn giả định mặc định 100 triệu đồng, đổi bằng `--capital`, biến `CAPITAL_VND` hoặc biến Actions `CAPITAL_VND`. Tỷ trọng là tỷ trọng thật sau làm tròn lô.
- **Đang giữ**: không biết khối lượng thực tế đã vào, nên khối lượng hiển thị là mục tiêu theo β hôm nay; giá vào và lãi/lỗ chân tính từ giá đóng cửa ngày phát tín hiệu.
- **Đóng vị thế**: ghi "toàn bộ" vì không theo dõi sổ lệnh.
- **Giá**: nghìn đồng, hai chữ số thập phân; số kiểu Việt Nam (dấu phẩy thập phân, dấu trừ thật).
- **Cắt lỗ z = ∓3** (`--stop-z`, mặc định 3, 0 = tắt): bổ sung của thẻ theo yêu cầu của người dùng, **không thuộc chiến lược của chuyên đề** và chưa được kiểm chứng; thẻ luôn ghi rõ. Mỗi chân của lệnh mới hoặc vị thế đang giữ có **giá cắt lỗ**: giá đóng cửa phiên kế tiếp của chân đó khiến z chạm ∓3, giải chính xác từ công thức z (cửa sổ gồm cả phiên đó), giả định chân còn lại giữ nguyên giá, dùng α và β của ngày kế, tính lại mỗi ngày. Chân mua cắt khi giá ≤ mức, chân bán khống cắt khi giá ≥ mức. Trạng thái: z vượt ngưỡng ngay khi có tín hiệu là KHÔNG VÀO LỆNH; vượt khi đang giữ là CẮT LỖ (đóng toàn bộ); các ngày sau trong cùng chu kỳ là ĐÃ CẮT LỖ (đứng ngoài đến khi z về 0), nên không lặp cảnh báo mỗi ngày mà không cần sổ lệnh.
- **Cảnh báo** luôn tính từ dữ liệu: phiên chưa đóng cửa, không tải được giá, lịch sử giá bị điều chỉnh, bỏ phiên thiếu mã, dữ liệu cũ, chưa có giá phiên hôm nay, cặp chưa qua kiểm định đồng liên kết, chân bán khống.

## 5. Không được làm

1. Đưa số liệu hiệu suất (Sharpe, sụt giảm, kết quả backtest) vào bản gửi đi, hoặc bỏ cảnh báo trạng thái dữ liệu khỏi thẻ.
2. Trình bày giá tạm tính như tín hiệu đã chốt.
3. Giấu cảnh báo hoặc bỏ nhãn trạng thái.
4. Nêu chân bán khống như thể mua bán bình thường.
5. Hard-code con số hoặc câu kết luận; dùng tài nguyên ngoài hoặc JavaScript làm việc khác ngoài chuyển tab (không gọi mạng, không tải thư viện).
6. Tô nổi bật một phương pháp vì nó cho kết quả đẹp hơn.

## 6. Kiểm thử

`tests/test_recommend.py` (logic hành động, khối lượng, cảnh báo, không lẫn số liệu backtest), `tests/test_stoploss.py` (công thức cắt lỗ so với hàm z thật, giá cắt đưa pipeline đầy đủ trên giá thật về đúng ∓3, hướng từng chân, các trạng thái cắt lỗ), `tests/test_render.py` (HTML tương tác một file không tài nguyên ngoài, trang tĩnh chỉ một phương pháp, bấm tab và phím mũi tên đổi panel và aria, mở bằng `#hash`, tắt JS vẫn hiện đủ, chống chèn mã, SVG khi thiếu dữ liệu, độ tương phản, không cuộn ngang ở 1048px và 390px, xuất PNG), `tests/test_live_report.py` (ghép giá, tạm tính, nhánh dự phòng, giới hạn embed Discord, chạy trọn quy trình với máy chủ Discord giả).

## 7. Dashboard backtest và vị trí các disclaimer

**Vai trò.** Trang riêng để theo dõi kết quả nghiên cứu, chỉ dùng trên máy (cần `outputs/<mode>/` đầy đủ), không gửi đi, không chạy trên GitHub Actions. Dùng chung CSS, tab và bảng màu với thẻ khuyến nghị. Khi dùng trên máy (`--local`), hai bản có thanh nút chuyển qua lại ở đầu trang; bản gửi đi không có thanh này.

**Bố cục.** Giống thẻ để quen mắt: tiêu đề kèm nhãn ĐÃ ĐÓNG BĂNG; thanh tab bốn phương pháp (OLS tĩnh mở sẵn, mỗi tab ghi Sharpe ròng ngoài mẫu); trong mỗi panel: câu kết luận, bốn ô số, rồi năm mục đánh số, mỗi mục một biểu đồ hoặc một bảng nhỏ và một **câu tiêu đề nêu điều nó cho thấy** (tính từ dữ liệu): (1) phí làm Sharpe giảm bao nhiêu; (2) Sharpe theo năm; (3) Sharpe ngoài mẫu nằm đâu trong phân phối mẫu trong; (4) lãi lỗ tích lũy ngoài mẫu; (5) độ nhạy chi phí và chân mua. Chung cho cả bốn phương pháp: so sánh với phương pháp khác, bảng đồng liên kết 28 cặp (thu gọn), và mục **Giới hạn và lưu ý** (viền cam, mở sẵn). Chỉ năm biểu đồ mỗi panel, giá trị ghi ngay trên cột; không có bảng dày đặc.

**Nguyên tắc.** Mọi con số lấy từ file kết quả đã đóng băng, không tính lại backtest; mọi câu kết luận tính từ dữ liệu (đổi dữ liệu thì câu đổi theo); các phân tích làm sau khi đã xem mẫu ngoài (theo năm, phân phối cửa sổ) mang nhãn "mô tả, làm sau khi xem mẫu ngoài"; Sharpe ròng luôn đi cùng Sharpe trước phí; không tô nổi một phương pháp vì số đẹp.

**Phân chia disclaimer giữa hai bản.**

| Nội dung | Thẻ gửi đi | Dashboard backtest |
|---|---|---|
| Trạng thái dữ liệu (tạm tính, không tải được giá, dữ liệu cũ, lịch sử giá đổi, bỏ phiên thiếu mã, chưa có giá hôm nay) | **Giữ**: ảnh hưởng trực tiếp đến lệnh hôm nay | Không áp dụng |
| Chân bán khống chỉ áp dụng nếu đang nắm mã | **Giữ** (một dòng, ký hiệu `*`) | Phân tích đầy đủ ở "Giới hạn và lưu ý" |
| Cắt lỗ là bổ sung chưa kiểm chứng | **Giữ** (một dòng) | Giải thích đầy đủ |
| Không phải khuyến nghị đầu tư | **Giữ** (một dòng, kèm con trỏ tới backtest) | Có |
| Chưa qua kiểm định đồng liên kết; beta động chưa hơn tĩnh; phí bào mòn; mẫu ngắn, ít lệnh; ngưỡng đổi sau khi xem mẫu ngoài; phí là giả định; thiên lệch sống sót; phiên cuối bị ép về 0 | **Chuyển đi** | **Có**, kèm số liệu tính từ dữ liệu |

Lý do giữ lại một số dòng: cảnh báo trạng thái dữ liệu làm đổi nghĩa của con số hôm nay (ví dụ phiên chưa đóng cửa), và hai dòng về bán khống và cắt lỗ nằm ngay cạnh hành động mà chúng giới hạn. Phần còn lại là bối cảnh nghiên cứu, đứng ở nơi người xem đang đánh giá độ tin cậy.

**Kiểm thử** (`tests/test_backtest.py`): bộ vẽ SVG (mốc trục, nhãn không làm tròn sai, thiếu dữ liệu, nhãn không đè nhau); trang tự chứa, không tài nguyên ngoài; mọi con số khớp file kết quả; đủ các disclaimer đã chuyển; câu chữ đổi theo dữ liệu; thẻ và backtest không lẫn nội dung nghiên cứu của nhau; bấm tab, tắt JS, không cuộn ngang ở 1048px và 390px; chạy `--local` thật và bấm thanh chuyển qua lại bằng trình duyệt.
