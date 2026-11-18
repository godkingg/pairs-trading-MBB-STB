# Research note: Pairs trading với hệ số phòng hộ động trên cổ phiếu ngân hàng VN30

Văn bản này ghi lại những gì repo đã làm và đã tìm thấy, ở mức đủ để người đọc kiểm tra lại từng con số. Mọi số liệu được lấy từ kết quả chạy mô hình đã đóng băng tại phiên 28/08/2026 và được đối chiếu tự động bằng `python tools/check_research_note.py` (xem Mục 7). Văn bản không thay thế chuyên đề cuối khóa; nơi hai văn bản khác nhau thì chuyên đề và dàn ý của nó là căn cứ cuối cùng. Chữ [CẦN BỔ SUNG] đánh dấu điều chưa có nguồn hoặc chưa được xác minh, và không được diễn giải như kết luận.

## 1. Mục tiêu và câu hỏi nghiên cứu

### 1.1. Mục tiêu

Nghiên cứu đánh giá một cách có kiểm soát liệu chiến lược pairs trading dùng hệ số phòng hộ động có cho lợi nhuận điều chỉnh rủi ro sau chi phí tốt hơn hệ số phòng hộ tĩnh hay không, trên cổ phiếu ngân hàng thuộc chỉ số VN30. Bốn cách ước lượng hệ số phòng hộ (beta) được so sánh trên cùng dữ liệu, cùng quy tắc giao dịch và cùng chi phí: bình phương nhỏ nhất thông thường (OLS) ước lượng một lần trên mẫu trong (OLS tĩnh), OLS trượt trên cửa sổ 60 phiên, bộ lọc Kalman, và một mô hình học máy dự báo trực tiếp beta của 20 phiên kế tiếp (ML-β). Mục tiêu được viết thành câu hỏi có thể bị bác bỏ, vì kết quả thực tế không ủng hộ nhận định rằng beta động tốt hơn beta tĩnh.

### 1.2. Câu hỏi và giả thuyết

Câu hỏi thứ nhất hỏi các cặp ngân hàng có quan hệ đồng liên kết đủ mạnh sau hiệu chỉnh đa kiểm định hay không. Câu hỏi thứ hai hỏi beta động có phòng hộ tốt hơn beta tĩnh không, và điều đó có chuyển thành Sharpe ròng và mức sụt giảm tối đa tốt hơn ngoài mẫu không. Câu hỏi thứ ba hỏi ML-β có tạo thêm giá trị so với OLS trượt và Kalman không. Câu hỏi thứ tư hỏi chiến lược còn hiệu quả hay không nếu chỉ giữ chân mua, so với mua giữ ngẫu nhiên cùng độ dài. Giả thuyết H1 cho rằng hệ số phòng hộ động (Kalman, ML-β) cho Sharpe ròng ngoài mẫu cao hơn OLS tĩnh. Giả thuyết H2 cho rằng ML-β cho Sharpe ròng ngoài mẫu cao hơn OLS trượt và Kalman. Cả hai chiều kết quả đều được báo cáo.

## 2. Dữ liệu

### 2.1. Nguồn và phạm vi

Dữ liệu là giá đóng cửa ngày (nghìn đồng) lấy qua thư viện vnstock phiên bản 6, nguồn DNSE, của 11 ngân hàng thuộc VN30. Chuỗi chung gồm 1.661 phiên từ 02/01/2020 đến 28/08/2026. Mẫu trong gồm 1.499 phiên, đến hết 31/12/2025; mẫu ngoài gồm 162 phiên, từ 05/01/2026 đến 28/08/2026, và chỉ được dùng một lần ở bước so sánh cuối. [CẦN BỔ SUNG: giá có hay không được điều chỉnh cổ tức và chia tách.] Chỉ số thời gian được chuẩn hóa về ngày để phiên cuối năm 2025 không bị xếp nhầm vào mẫu ngoài.

### 2.2. Kiểm tra và xử lý

Mã nào có dù chỉ một ô trống đều bị loại, không bù và không lấp. Ba mã bị loại là ACB (5 ô trống), LPB (10 ô) và VIB (7 ô), tổng cộng 22 ô, đều là lỗ hổng nằm giữa chuỗi. Còn lại 8 mã là BID, CTG, HDB, MBB, STB, TCB, VCB và VPB, tạo thành 28 cặp. Biên độ giá ngày của Sở Giao dịch Chứng khoán Thành phố Hồ Chí Minh (HOSE) là ±7%; có 27 ngày vượt 7% do vượt trần hoặc sàn nhẹ, và không ngày nào vượt ngưỡng nghi lỗi 7,5%, nên không cần xử lý thêm. Tương quan lợi suất ngày trung bình giữa các mã là 0,59. Đặc điểm từng mã được nêu trong Bảng 1.

Bảng 1. Mô tả dữ liệu của 8 mã được giữ

| Mã | Giá đầu (nghìn đồng) | Giá cuối (nghìn đồng) | Độ lệch chuẩn lợi suất ngày (%) |
|---|---|---|---|
| BID | 24,48 | 36,85 | 2,10 |
| CTG | 9,69 | 31,95 | 2,11 |
| HDB | 4,23 | 21,38 | 2,07 |
| MBB | 4,95 | 21,05 | 1,97 |
| STB | 10,20 | 75,50 | 2,47 |
| TCB | 7,34 | 22,27 | 2,12 |
| VCB | 38,90 | 60,10 | 1,65 |
| VPB | 5,22 | 22,06 | 2,21 |

Nguồn: Tác giả tính toán.

## 3. Phương pháp

### 3.1. Tín hiệu và quy tắc giao dịch

Spread của một cặp là phần chênh giữa giá mã thứ nhất và giá mã thứ hai nhân với beta, đã trừ hệ số chặn, trong đó beta và hệ số chặn chỉ được ước lượng từ dữ liệu đến phiên trước. Spread được chuẩn hóa thành điểm Z trên cửa sổ trượt 20 phiên, gồm cả phiên hiện tại, và 80 phiên đầu bị bỏ để các ước lượng ổn định. Chiến lược vào lệnh khi giá trị tuyệt đối của Z lớn hơn 2 (Z dưới −2 thì mua spread, Z trên 2 thì bán spread) và thoát khi Z quay về 0, theo quy ước hai độ lệch chuẩn (Gatev et al., 2006). Chỉ mở lệnh khi beta dương. Tín hiệu tính trên giá đóng cửa phiên t và vị thế hưởng lợi suất từ phiên t+1. Lãi lỗ được tính theo số cổ phiếu từng chân, chuẩn hóa theo vốn gộp bằng giá chân thứ nhất cộng giá trị tuyệt đối của beta nhân giá chân thứ hai, với phí 0,23% mỗi chân mỗi lần giao dịch. [CẦN BỔ SUNG: cơ sở và nguồn của mức phí 0,23%.]

Ngưỡng ban đầu của thiết kế là vào lệnh ở 1,5 và thoát ở 0,5. Sau khi đã xem kết quả mẫu ngoài, tác giả chuyển sang khung chuẩn 2 và 0 để tránh dùng ngưỡng không có cơ sở. Vì vậy mọi kết quả mẫu ngoài trong văn bản này được đọc như mô tả, không như kiểm định thuần túy.

### 3.2. Bốn cách ước lượng beta

OLS tĩnh ước lượng beta một lần trên mẫu trong rồi giữ cố định. OLS trượt ước lượng lại mỗi phiên trên 60 phiên gần nhất. Bộ lọc Kalman coi beta và hệ số chặn là biến ẩn đi theo bước ngẫu nhiên và cập nhật khi có giá mới (Elliott et al., 2005); giao dịch dùng ước lượng trước khi thấy giá của phiên đang xét để tránh nhìn trước tương lai. ML-β dự báo mức điều chỉnh tương đối của beta trong khối 20 phiên kế tiếp so với beta của OLS trượt, dùng tám biến đầu vào chỉ lấy từ dữ liệu trước khối. Dự báo bằng 0 chính là OLS trượt, nên OLS trượt là mốc đối chứng bắt buộc. Cách đặt bài toán này tránh việc phải dự báo beta tuyệt đối, vốn rất khác nhau giữa các cặp.

### 3.3. Quy trình chọn mô hình và bước kiểm tra mức cải thiện tối đa

Trước khi huấn luyện, nghiên cứu chạy một phép thử gọi là bước kiểm tra mức cải thiện tối đa (oracle). Giả sử nhà đầu tư biết trước chính xác beta phù hợp nhất cho 20 phiên kế tiếp, điều không thể có trong thực tế và chỉ dùng như một phép thử. Kết quả là giới hạn trên của lợi ích mà bất kỳ mô hình dự báo nào có thể mang lại, vì mô hình thật sự chỉ dự đoán được một phần của đáp án. Nếu ngay cả khi biết trước đáp án mà phòng hộ và hiệu quả giao dịch vẫn không tốt hơn cách làm đơn giản thì không có dư địa để mô hình học, và nghiên cứu dừng lại, quay về OLS trượt. Nếu có cải thiện rõ rệt thì mới có cơ sở để huấn luyện. Phép thử này giống làm bài kiểm tra khi đã có đáp án: nếu có đáp án mà vẫn không được điểm cao hơn thì việc luyện thi không giúp ích.

Mô hình được chọn bằng kiểm tra chéo có loại bỏ vùng sát biên (Purged K-fold; López de Prado, 2018), chia mẫu trong thành 5 phần theo khối thời gian và bỏ 2 khối (40 phiên) sát hai phía phần kiểm tra để thông tin không lọt từ bên này sang bên kia. Chỉ tiêu chọn là hiệu quả phòng hộ (HE), tức tổng bình phương rủi ro dư khi dùng beta dự báo chia cho cùng đại lượng khi dùng beta mốc; tỷ số nhỏ hơn 1 nghĩa là phòng hộ tốt hơn. Ba mô hình hồi quy được thử với siêu tham số cố định (Ridge, rừng ngẫu nhiên theo Breiman, 2001, và tăng cường gradient), và khi chênh lệch dưới 0,002 thì chọn mô hình đơn giản hơn. Sau đó mô hình được triển khai theo kiểu cuốn chiếu về phía trước, huấn luyện lại sau mỗi khối và chỉ học từ các khối cách khối dự báo ít nhất ba khối, nên mẫu ngoài không tham gia chọn mô hình.

### 3.4. Chỉ tiêu và suy luận thống kê

Chỉ tiêu chính là Sharpe ròng sau phí ngoài mẫu (Sharpe, 1994), năm hóa với lãi suất phi rủi ro bằng 0. Các chỉ tiêu phụ gồm Sharpe gộp, mức sụt giảm tối đa (MDD) trên lãi lỗ tích lũy, tổng lãi lỗ, số lệnh và tỷ lệ phiên giữ vị thế có lãi. Suy luận có hai lớp. Lớp thứ nhất so sánh chênh lệch Sharpe ròng theo cặp bằng bootstrap lấy mẫu theo mã, vì các cặp dùng chung mã nên không độc lập. Lớp thứ hai dùng riêng cặp được chọn, với bootstrap dừng (Politis & Romano, 1994) và kiểm định Ledoit-Wolf về chênh lệch hai tỷ số Sharpe (Ledoit & Wolf, 2008). Hai so sánh chính là ML-β với Kalman và ML-β với OLS trượt. Hệ số hiệu chỉnh Bonferroni được giữ ở mức 4 như đã khai báo trước, thận trọng hơn mức cần thiết cho hai so sánh; kết luận không đổi nếu dùng mức 2 vì khoảng tin cậy 95% chưa hiệu chỉnh của cả hai so sánh đã chứa 0. Một phương pháp chỉ được gọi là tốt hơn có ý nghĩa khi cả hai lớp cùng ủng hộ; chỉ một lớp là gợi ý; không đạt là không phân biệt được, và đó là một kết luận hợp lệ.

## 4. Kết quả

### 4.1. Đồng liên kết

Kiểm định Engle-Granger (Engle & Granger, 1987) với giá trị tới hạn của MacKinnon (1991) được chạy trên mẫu trong cho cả 28 cặp. Chỉ 4 cặp (14%) có p-value thô dưới 0,05, trong khi nếu không có quan hệ nào thì kỳ vọng ngẫu nhiên là khoảng 1,4 cặp (5%). Sau hiệu chỉnh Bonferroni hoặc Benjamini-Hochberg, không cặp nào còn ý nghĩa. Cặp được chọn bằng quy tắc cơ học là MBB-STB, có p thô thấp nhất là 0,0069, nhưng p đã hiệu chỉnh là 0,1919 theo Bonferroni và 0,1628 theo Benjamini-Hochberg (Bảng 2). Đây là cặp ít tệ nhất trong 28 cặp chứ chưa phải bằng chứng đồng liên kết mạnh. Hệ quả là chiến lược chỉ nên được đọc như một công cụ giao dịch thống kê, không như bằng chứng của quan hệ cân bằng dài hạn.

Bảng 2. Đồng liên kết, năm cặp có p-value thô thấp nhất (mẫu trong)

| Cặp | p thô | p Bonferroni | p Benjamini-Hochberg |
|---|---|---|---|
| MBB-STB | 0,0069 | 0,1919 | 0,1628 |
| BID-VCB | 0,0129 | 0,3623 | 0,1628 |
| CTG-MBB | 0,0174 | 0,4885 | 0,1628 |
| CTG-STB | 0,0384 | 1,0000 | 0,2687 |
| CTG-HDB | 0,1673 | 1,0000 | 0,9368 |

Nguồn: Tác giả tính toán.

### 4.2. Chất lượng phòng hộ trong mẫu trong

Beta được ước lượng theo mức giá thay vì theo thay đổi giá. Hồi quy theo thay đổi giá phòng hộ tốt hơn rõ (log tỷ số HE là −0,232, khoảng tin cậy 95% từ −0,292 đến −0,173), nhưng hệ số thông tin giữa tín hiệu và lợi suất 5 phiên tới không khác biệt có ý nghĩa (chênh −0,0013, khoảng tin cậy từ −0,014 đến +0,017). Theo quy tắc khai báo trước, chỉ đổi không gian ước lượng khi thắng cả hai tiêu chí, nên mức giá được giữ.

Bảng 3 cho thấy Kalman và ML-β đều phòng hộ tốt hơn OLS trượt trong mẫu trong, còn OLS trượt không khác OLS tĩnh. Kalman giảm khoảng 19% và ML-β giảm khoảng 12% phương sai phòng hộ so với OLS trượt.

Bảng 3. Hiệu quả phòng hộ trong mẫu trong (log tỷ số tổng bình phương rủi ro dư, nhỏ hơn 0 là tốt hơn)

| So sánh | Log tỷ số | Khoảng tin cậy 95% | Giảm phương sai (%) |
|---|---|---|---|
| Kalman so với OLS trượt | −0,214 | từ −0,269 đến −0,152 | 19,3 |
| ML-β so với OLS trượt | −0,129 | từ −0,179 đến −0,077 | 12,1 |
| OLS trượt so với OLS tĩnh | +0,045 | từ −0,035 đến +0,121 | −4,6 |

Nguồn: Tác giả tính toán.

Một bài học phương pháp đến từ cặp chính. Cùng một chiến lược trên mẫu trong cho Sharpe ròng 1,91 khi tín hiệu lấy từ trạng thái Kalman sau khi đã thấy giá của phiên và lãi lỗ tính theo chênh lệch spread (cách làm cũ), và 2,13 khi tín hiệu lấy từ trạng thái trước cập nhật; nhưng khi lãi lỗ được tính theo số cổ phiếu từng chân thì Sharpe ròng chỉ còn −0,78 và −0,67. Chênh lệch giữa hai kiểu tín hiệu rất nhỏ, nên phần lớn mức chênh đến từ cách tính lãi lỗ, không phải từ việc nhìn trước tương lai. Vì vậy lãi lỗ luôn phải tính theo số cổ phiếu từng chân.

### 4.3. Học máy dự báo beta

Có 1.722 trên 1.876 dòng quan sát trong mẫu trong là hợp lệ (92%). Bước kiểm tra mức cải thiện tối đa đạt cả hai điều kiện: nếu biết trước beta của khối kế tiếp thì log tỷ số HE là −0,108 (khoảng tin cậy 95% từ −0,195 đến −0,039) và Sharpe ròng mẫu trong cao hơn OLS trượt (chênh trung vị +0,75, khoảng tin cậy từ +0,44 đến +1,04). Vì có dư địa để học, việc huấn luyện được tiến hành, với lưu ý đây chỉ là cận trên không thể đạt được ngoài đời.

Cả ba mô hình đều tốt hơn mốc OLS trượt trong kiểm tra chéo (Bảng 4). Rừng ngẫu nhiên được chọn theo quy tắc khai báo trước vì có log HE thấp nhất, hơn Ridge 0,0028, vượt ngưỡng hòa 0,002 vừa đủ. Tuy nhiên các khoảng tin cậy của ba mô hình chồng lấn hoàn toàn, nên chênh lệch giữa chúng nằm trong nhiễu; Ridge thậm chí tốt nhất theo độ giảm sai số bình phương và tương quan hạng, và có thể được lập luận là lựa chọn gọn nhẹ hơn.

Bảng 4. Kiểm tra chéo Purged K-fold trên mẫu trong cho ML-β

| Mô hình | Log HE | Khoảng tin cậy 95% | Độ giảm sai số bình phương | Tương quan hạng | Biến động beta giữa các khối |
|---|---|---|---|---|---|
| Ridge | −0,170 | từ −0,224 đến −0,117 | 0,246 | 0,472 | 1,43 |
| Rừng ngẫu nhiên | −0,173 | từ −0,225 đến −0,121 | 0,240 | 0,463 | 1,71 |
| Tăng cường gradient | −0,167 | từ −0,214 đến −0,119 | 0,246 | 0,466 | 1,90 |
| Mốc OLS trượt | 0,000 | không áp dụng | 0,000 | không áp dụng | 2,19 |

Nguồn: Tác giả tính toán.

Khi triển khai cuốn chiếu về phía trước trong mẫu trong, ML-β phòng hộ tốt hơn OLS trượt (log HE −0,129, khoảng tin cậy từ −0,180 đến −0,077) nhưng chênh lệch Sharpe ròng chỉ là +0,050 (khoảng tin cậy từ −0,097 đến +0,140). Phòng hộ tốt hơn chưa chuyển thành lợi nhuận. Một giả thuyết, chưa được kiểm định trực tiếp, là beta bám giá nhanh có thể hấp thụ một phần độ lệch mà chiến lược định khai thác; điều này được gợi ý gián tiếp bởi việc OLS trượt và Kalman, đều là các bộ ước lượng thích nghi, kém OLS tĩnh ngoài mẫu.

### 4.4. Hiệu quả giao dịch ngoài mẫu

Với cặp MBB-STB (Bảng 5), OLS tĩnh có Sharpe ròng cao nhất (1,76) và Kalman thấp nhất (−0,37), nhưng mỗi phương pháp chỉ có từ 3 đến 8 lệnh trong 162 phiên nên khoảng tin cậy rất rộng. Chênh lệch Sharpe của ML-β so với Kalman là +1,38 (khoảng tin cậy 95% từ −0,61 đến +3,44) và so với OLS trượt là −0,42 (từ −2,41 đến +1,30); p-value Ledoit-Wolf sau Bonferroni đều bằng 1,00. Không có chênh lệch nào có ý nghĩa thống kê.

Bảng 5. Cặp MBB-STB ngoài mẫu (sau phí)

| Phương pháp | Sharpe ròng | MDD (%) | Tỷ số Calmar | Số lệnh |
|---|---|---|---|---|
| OLS tĩnh | 1,76 | −9,9 | 1,47 | 6 |
| OLS trượt | 1,42 | −4,6 | 2,12 | 3 |
| Kalman | −0,37 | −8,7 | −0,30 | 8 |
| ML-β | 1,01 | −5,1 | 1,26 | 4 |

Nguồn: Tác giả tính toán.

Trên toàn bộ 28 cặp (Bảng 6), Sharpe ròng trung vị của OLS tĩnh là +0,11 và là phương pháp duy nhất dương; ML-β đạt −0,33, OLS trượt −0,62 và Kalman −0,81. Hai so sánh chính đều là không phân biệt được: ML-β trừ Kalman có chênh trung vị 0,00 (khoảng tin cậy hiệu chỉnh từ −0,97 đến +0,61) và ML-β trừ OLS trượt có chênh +0,11 (từ −0,40 đến +0,60).

Bảng 6. Sharpe và mức sụt giảm tối đa ngoài mẫu, trung vị qua 28 cặp

| Phương pháp | Sharpe gộp | Sharpe ròng | MDD (%) |
|---|---|---|---|
| OLS tĩnh | 0,48 | 0,11 | −7,5 |
| OLS trượt | −0,09 | −0,62 | −10,1 |
| Kalman | −0,14 | −0,81 | −8,7 |
| ML-β | 0,14 | −0,33 | −8,0 |

Nguồn: Tác giả tính toán.

Về giả thuyết, H1 (beta động tốt hơn beta tĩnh) không được ủng hộ, và H2 (ML-β tốt hơn OLS trượt và Kalman) không được ủng hộ vì không phân biệt được. Chênh lệch của OLS trượt so với OLS tĩnh là −0,93 (khoảng tin cậy 95% từ −1,63 đến −0,18) và của Kalman so với OLS tĩnh là −0,41 (từ −0,93 đến −0,11); hai con số này chỉ có tính mô tả, nằm ngoài họ kiểm định chính và chưa hiệu chỉnh đa kiểm định. Cần lưu ý OLS tĩnh được ước lượng trên chính mẫu trong, nên thuận lợi trong mẫu trong; so sánh công bằng nằm ở mẫu ngoài.

Bảng 7. So sánh chính giữa các phương pháp (chênh lệch Sharpe ròng ngoài mẫu)

| So sánh | Lớp 1: trung vị 28 cặp | Lớp 1: khoảng tin cậy Bonferroni | Lớp 2: chênh MBB-STB | Lớp 2: p Ledoit-Wolf sau Bonferroni | Kết luận |
|---|---|---|---|---|---|
| ML-β trừ Kalman | 0,00 | từ −0,97 đến +0,61 | +1,38 | 1,00 | Không phân biệt được |
| ML-β trừ OLS trượt | +0,11 | từ −0,40 đến +0,60 | −0,42 | 1,00 | Không phân biệt được |

Nguồn: Tác giả tính toán.

### 4.5. Chiến lược chỉ giữ chân mua và độ vững

Thị trường chưa cho bán khống phổ biến [CẦN BỔ SUNG: đối chiếu quy định hiện hành], nên chiến lược đầy đủ chỉ dùng để so sánh phương pháp và khả năng áp dụng được đánh giá qua chân mua. Khi chỉ giữ chân mua, Sharpe ròng trung vị qua các cặp nằm từ −0,06 đến −0,26 ở cả bốn phương pháp, và lợi suất ròng mỗi lượt giữ không hơn mua giữ ngẫu nhiên cùng độ dài: xác suất mua giữ ngẫu nhiên không kém lượt theo tín hiệu là 0,55 với OLS tĩnh, 0,54 với OLS trượt, 0,30 với Kalman và 0,73 với ML-β. Chân mua chưa cho thấy lợi thế.

Chi phí giao dịch bào mòn phần lớn lợi nhuận gộp (Bảng 8). Với OLS tĩnh, Sharpe giảm từ 0,48 (gộp) xuống 0,11 (ròng), tức giảm 77%; nhân đôi phí đưa Sharpe ròng về −0,38, và phí vay 3% và 6% một năm đưa về +0,03 và −0,05. Cân bằng lại theo ngưỡng 10% hầu như không thay đổi kết quả.

Bảng 8. Độ nhạy của Sharpe ròng ngoài mẫu với giả định chi phí (trung vị qua 28 cặp)

| Giả định | OLS tĩnh | OLS trượt | Kalman | ML-β |
|---|---|---|---|---|
| Phí ×0 | +0,48 | −0,09 | −0,14 | +0,14 |
| Phí ×1 | +0,11 | −0,62 | −0,81 | −0,33 |
| Phí ×2 | −0,38 | −1,26 | −1,28 | −0,86 |
| Cân bằng lại theo ngưỡng 10% | +0,11 | −0,63 | −0,79 | −0,33 |
| Phí vay 3% | +0,03 | −0,70 | −0,87 | −0,40 |
| Phí vay 6% | −0,05 | −0,77 | −0,94 | −0,47 |

Nguồn: Tác giả tính toán.

### 4.6. Thử tối ưu ngưỡng vào lệnh

Phần này kiểm tra xem tối ưu ngưỡng có thêm giá trị so với khung chuẩn hay không, chỉ chọn trên mẫu trong. Sharpe ròng mẫu trong của cặp MBB-STB (trung bình đều bốn phương pháp) âm ở mọi ngưỡng đủ số lệnh và tăng dần khi ngưỡng cao hơn, nghĩa là khi số lệnh giảm; vì vậy đường cong chủ yếu phản ánh chi phí giao dịch giảm chứ không phải tín hiệu tốt hơn. Kiểm định Reality Check cho thống kê t lớn nhất 2,20 tại ngưỡng 3,0 với p = 0,049. Chọn lại ngưỡng hằng năm trong mẫu trong cho Sharpe −0,63 so với −0,95 của ngưỡng chuẩn, chênh +0,31 (khoảng tin cậy 95% từ −0,24 đến +0,86, chứa 0). Trên 28 cặp, ngưỡng tối ưu đã làm mượt có trung vị 3,0 (tứ phân vị từ 2,69 đến 3,00) và chỉ 7% số cặp có tối ưu đúng bằng 2,0. Ngưỡng 2,75 được chọn trên mẫu trong không đạt hai trong năm điều kiện chấp nhận (nằm ở biên tập ngưỡng đủ lệnh, và Sharpe ròng mẫu trong tại đó vẫn âm), nên khung chuẩn 2 và 0 được giữ. Độ nhạy của ngưỡng thoát trên mẫu trong là −0,73 khi thoát ở 0, −0,72 khi thoát ở ±0,25 và −0,66 khi thoát ở ±0,5.

### 4.7. Vì sao Sharpe ròng mẫu trong âm còn mẫu ngoài dương

Phân tích này được làm sau khi đã xem kết quả mẫu ngoài, chỉ có tính mô tả và không được dùng để đổi bất kỳ lựa chọn nào của nghiên cứu (notebook 08; việc đọc mẫu ngoài này được ghi trong tệp khóa mẫu ngoài). Với cặp MBB-STB, Sharpe ròng tính từ phiên đầu tiên có điểm Z cho thấy ba trong bốn phương pháp đổi dấu từ âm ở mẫu trong sang dương ở mẫu ngoài: OLS tĩnh từ −0,227 lên +1,761, OLS trượt từ −0,950 lên +1,425 và ML-β từ −0,602 lên +1,009, trong khi Kalman vẫn âm (−0,686 và −0,369). Với trung bình đều của bốn phương pháp, Sharpe là −0,753 ở mẫu trong và +1,330 ở mẫu ngoài. Trên trung vị 28 cặp, chỉ OLS tĩnh đổi dấu, từ −0,169 lên +0,110.

Theo từng năm dương lịch, Sharpe của trung bình đều là +1,02 năm 2021, −2,01 năm 2022, −1,41 năm 2023, −1,61 năm 2024 và −0,78 năm 2025, tức bốn trong năm năm của mẫu trong âm, rồi +1,33 năm 2026 (mới 162 phiên). Sai số chuẩn xấp xỉ của một Sharpe năm hóa trên 162 phiên là khoảng 1,25 nếu lợi suất độc lập và phân phối chuẩn, và bootstrap cho 1,06 với trung bình đều ở mẫu ngoài. Với sai số cỡ đó, chênh lệch cỡ 0,1 giữa hai phương pháp gần như không mang thông tin.

Mẫu trong có 1.258 cửa sổ 162 phiên liên tiếp, chồng lấn nhau, và Sharpe của trung bình đều trải từ −3,13 đến +2,21 với trung vị −1,15. Giá trị mẫu ngoài +1,33 nằm trong khoảng này; 5,2% số cửa sổ có Sharpe không thấp hơn, và 1 trong 8 khối không chồng lấn. Theo từng phương pháp, tỷ lệ cửa sổ không thấp hơn mẫu ngoài là 12,6% với OLS tĩnh, 2,0% với OLS trượt, 39,0% với Kalman và 2,4% với ML-β; như vậy với OLS trượt và ML-β, mẫu ngoài nằm ở đuôi trên của phân phối mẫu trong. Vì các cửa sổ chồng lấn, các tỷ lệ này không phải p-value. Kiểm định z cho chênh lệch Sharpe giữa mẫu ngoài và mẫu trong theo sai số chuẩn độc lập cho p = 0,11 với trung bình đều, thấp nhất là p = 0,07 với OLS trượt, nên không có chênh lệch nào có ý nghĩa ở mức 5%.

Kết luận mô tả là giá trị mẫu ngoài nằm trong phân phối của mẫu trong ở cả bốn phương pháp, nên không cần giả thuyết đổi chế độ thị trường để giải thích kết quả. Điều này không có nghĩa là giả thuyết đó đã bị loại trừ: với cỡ mẫu này, không thể phân biệt nhiễu mẫu với một thay đổi thật nhưng nhỏ.

## 5. Hạn chế

Có sáu hạn chế cần đọc cùng mọi kết quả ở trên. Thứ nhất, chỉ có một cặp minh họa và mẫu ngoài ngắn (162 phiên, vài lệnh mỗi cặp), nên khoảng tin cậy rộng và sức mạnh thống kê thấp. Thứ hai, quy tắc vào và ra lệnh được đổi sau khi đã xem mẫu ngoài (Mục 3.1). Thứ ba, danh sách mã được cố định theo hiện tại và các ngân hàng phụ thuộc lẫn nhau, nên có thể có thiên lệch sống sót; bootstrap theo mã chỉ giảm bớt chứ không loại bỏ sự phụ thuộc chéo. Thứ tư, mức phí 0,23% là giả định chưa có nguồn đối chiếu, và chưa tính thuế, phí lưu ký, biên độ trần sàn hay quy tắc T+ [CẦN BỔ SUNG: xác minh quy tắc T+ hiện hành]. Thứ năm, chưa thử nhóm ngành khác và chưa phòng hộ bằng hợp đồng tương lai VN30. Thứ sáu, các nhận định về nguyên nhân (ví dụ beta động hấp thụ độ lệch) là giả thuyết, chưa được kiểm định trực tiếp.

Ngoài ra có một sai lệch kỹ thuật đã được phát hiện và định lượng. Quy tắc giao dịch chỉ giữ hoặc mở lệnh tại phiên t khi beta của phiên t+1 dương, nhưng ở phiên cuối của dữ liệu (28/08/2026) beta của phiên kế tiếp chưa tồn tại, nên điều kiện luôn sai và mọi vị thế đang giữ bị ép về 0 ở phiên đó. Chạy lại với một hàng ngày kế cho thấy ảnh hưởng nhỏ nhưng có thật (Bảng 9): Sharpe ròng trung vị không đổi ở OLS tĩnh và OLS trượt, còn Kalman đổi từ −0,808 sang −0,793 và ML-β từ −0,331 sang −0,347; chênh lệch lớn nhất theo từng cặp là 0,066; riêng cặp MBB-STB với OLS tĩnh, Sharpe ròng từ 1,761 lên 1,784 và lãi ròng từ 14,60% lên 14,84%. Các con số trong văn bản này, cũng như trong chuyên đề, giữ nguyên theo kết quả đã đóng băng; sai lệch này không làm đổi bất kỳ kết luận nào.

Bảng 9. Ảnh hưởng của việc ép vị thế về 0 ở phiên cuối (ngoài mẫu)

| Phương pháp | Sharpe ròng trung vị, đóng băng | Sharpe ròng trung vị, sau sửa | Lệch lớn nhất theo cặp | Số cặp bị đổi |
|---|---|---|---|---|
| OLS tĩnh | 0,110 | 0,110 | 0,046 | 7 |
| OLS trượt | −0,625 | −0,625 | 0,026 | 5 |
| Kalman | −0,808 | −0,793 | 0,066 | 6 |
| ML-β | −0,331 | −0,347 | 0,055 | 7 |

Nguồn: Tác giả tính toán.

## 6. Giám sát trực tiếp

Repo kèm một quy trình báo cáo tự động (xem README). Phần này mô tả điều quy trình làm khác với nghiên cứu, để không nhầm hai thứ. Báo cáo chỉ nêu khuyến nghị của ngày hôm nay cho cặp MBB-STB: mã cần mua hoặc bán, giá, khối lượng và tỷ trọng theo một khoản vốn giả định. Ảnh và tin nhắn chỉ nói về OLS tĩnh, vì kết quả ở Mục 4 không ủng hộ việc các phương pháp còn lại hiệu quả hơn; bản tương tác đính kèm cho phép xem các phương pháp khác chỉ để tham khảo. Việc chọn OLS tĩnh làm trọng tâm không có nghĩa là OLS tĩnh đã được chứng minh hiệu quả: Sharpe ròng trung vị của nó ngoài mẫu là dương nhưng nhỏ, và cặp MBB-STB chưa qua kiểm định đồng liên kết. Báo cáo không chứa số liệu backtest và không tính lại backtest, vì làm vậy sẽ làm các con số trong Mục 4 không còn khớp với chuyên đề. Các con số đó nằm ở văn bản này, và một dashboard backtest riêng chạy trên máy (không gửi đi) hiển thị lại chúng từ các tệp kết quả đã đóng băng, cùng các giới hạn của chiến lược.

Phần tín hiệu trực tiếp dùng đúng các hàm của nghiên cứu, với ba điều chỉnh có chủ đích. Một là thêm hàng ngày kế để beta của phiên kế tiếp tồn tại, nên vị thế ở phiên cuối không bị ép về 0 như đã nêu ở Mục 5. Hai là cho phép ML-β dự báo khối 20 phiên đang dở dang; dự báo này chỉ dùng thông tin trước đầu khối nên không nhìn trước tương lai. Ba là các phiên mới chỉ được ghép vào chuỗi giá đóng băng khi có đủ giá của cả 8 mã, và lịch sử giá tải lại được so với bản đóng băng để phát hiện nguồn dữ liệu điều chỉnh giá quá khứ. Giá của phiên chưa đóng cửa chỉ cho giá trị tạm tính, vì chiến lược chỉ chốt tín hiệu theo giá đóng cửa. Việc tái hiện cho thấy trên chuỗi đóng băng, đường live cho z-score, beta và vị thế trùng khớp với kết quả đã lưu ở mọi phiên trừ phiên cuối.

Báo cáo còn hiển thị một mức cắt lỗ khi điểm Z đi ngược chiều tới ±3 cùng giá cắt tương ứng của từng chân, theo yêu cầu của người dùng. Quy tắc này không thuộc chiến lược của nghiên cứu, vốn không có cắt lỗ, và chưa được kiểm chứng, nên không con số nào trong văn bản này áp dụng cho nó.

Khối lượng trong báo cáo là một quy ước trình bày, không phải kết quả nghiên cứu: vốn giả định được chia theo hệ số phòng hộ và làm tròn xuống lô 100 cổ phiếu. Chân bán của một cặp là bán khống, điều thị trường chưa cho phổ biến [CẦN BỔ SUNG: đối chiếu quy định hiện hành], nên báo cáo luôn ghi rõ rằng chân này chỉ áp dụng nếu người dùng đang nắm mã đó.

## 7. Tái lập và đối chiếu số liệu

Các notebook 01, 02, 04, 05, 07 và 08 sinh ra kết quả của Mục 2 đến Mục 4; `python tools/export_research_tables.py` lưu những số mà notebook chỉ in ra màn hình (Bảng 3, Bảng 4, oracle, Phụ lục A) vào `outputs/real/tables/`, và `python tools/check_last_session_artifact.py` sinh Bảng 9. Lệnh `python tools/check_research_note.py` đọc các file đó và kiểm tra từng con số trong văn bản này; nếu một con số không khớp, lệnh báo lỗi và thoát với mã khác 0. Bảng 10 nêu nguồn của từng nhóm số liệu.

Bảng 10. Nguồn của số liệu trong văn bản này

| Nội dung | Bảng trong văn bản | File nguồn (trong `outputs/real/`) |
|---|---|---|
| Mô tả dữ liệu, mã bị loại | Bảng 1 | `table_descriptive_stats.csv`, `dropped_tickers.csv`, `tables/data_summary.json` |
| Đồng liên kết | Bảng 2 | `coint_table.csv`, `main_pair.json` |
| Hiệu quả phòng hộ, không gian beta, bảng 2×2 | Bảng 3 | `tables/hedge_efficiency_is.csv`, `beta_space.json`, `table_2x2_legacy.csv` |
| Oracle và kiểm tra chéo | Bảng 4 | `tables/ml_beta_oracle.json`, `tables/ml_beta_cv.csv`, `tables/is_sharpe_diff.json` |
| Cặp chính ngoài mẫu | Bảng 5 | `tables/main_pair_sharpe_mdd.csv`, `tables/layer2_main_pair.csv` |
| 28 cặp ngoài mẫu | Bảng 6 | `tables/pair_summary.csv`, `tables/secondary_metrics_oos.csv` |
| So sánh phương pháp | Bảng 7 | `tables/layer1_main.csv`, `tables/layer1_descriptive.csv`, `tables/verdict.csv` |
| Độ nhạy, chân mua | Bảng 8 | `tables/sensitivity.csv`, `tables/l2_long_only.csv` |
| Ngưỡng vào lệnh | Mục 4.6 | `tables/threshold_extras.json`, `tables/threshold_main_pair.csv` |
| Sharpe mẫu trong so với mẫu ngoài | Mục 4.7 | `tables/is_vs_oos_sharpe.json`, `tables/yearly_sharpe_main_pair.csv` |
| Sai lệch phiên cuối | Bảng 9 | `tables/last_session_effect.json` |

Nguồn: Tác giả tổng hợp.

## Tài liệu tham khảo

Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5-32.

Elliott, R. J., van der Hoek, J., & Malcolm, W. P. (2005). Pairs trading. Quantitative Finance, 5(3), 271-276.

Engle, R. F., & Granger, C. W. J. (1987). Co-integration and error correction: Representation, estimation, and testing. Econometrica, 55(2), 251-276.

Gatev, E., Goetzmann, W. N., & Rouwenhorst, K. G. (2006). Pairs trading: Performance of a relative-value arbitrage rule. Review of Financial Studies, 19(3), 797-827.

Ledoit, O., & Wolf, M. (2008). Robust performance hypothesis testing with the Sharpe ratio. Journal of Empirical Finance, 15(5), 850-859.

López de Prado, M. (2018). Advances in financial machine learning. Wiley.

MacKinnon, J. G. (1991). Critical values for cointegration tests. In R. F. Engle & C. W. J. Granger (Eds.), Long-run economic relationships (pp. 267-276). Oxford University Press.

Politis, D. N., & Romano, J. P. (1994). The stationary bootstrap. Journal of the American Statistical Association, 89(428), 1303-1313.

Sharpe, W. F. (1994). The Sharpe ratio. Journal of Portfolio Management, 21(1), 49-58.

Lưu ý: tên tạp chí, tập, số và trang của danh mục này lấy từ ghi chú của tác giả và cần được đối chiếu lại với bản gốc trước khi dùng trong văn bản nộp.
