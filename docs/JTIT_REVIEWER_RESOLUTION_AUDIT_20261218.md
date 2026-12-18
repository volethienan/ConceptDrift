# Đối chiếu hai reviewer JTIT với bộ nộp lại ngày 18/12/2026

## Phạm vi và cách đánh giá

Nhận xét gốc là `Jtit_reviewer.txt`. Căn cứ chính là bộ nộp lại `paper/jtit/resubmission/JTIT_R1_anonymous.pdf`, phụ lục `JTIT_R1_supplement_anonymous.pdf` và archive `JTIT_R1_anonymous_reproducibility.zip`. Không lấy các mock review cũ làm ý kiến của hai reviewer thật.

Áp dụng `academic-paper` ở cách đọc revision-coach để giữ đúng ý từng reviewer, `scientific-critical-thinking` để phân biệt mô tả, đối chứng và khả năng khái quát, và `pdf` để đọc bản nộp. Đây là đánh giá tư vấn dựa trên tài liệu hiện có, không phải quyết định của tạp chí hay chứng nhận pipeline.

Các mức đánh giá:

- **Đã xử lý trong bộ nộp lại**: tài liệu hoặc kết quả hiện có trả lời trực tiếp yêu cầu trong phạm vi nghiên cứu.
- **Một phần**: đã bổ sung nhưng còn khoảng trống có thể ảnh hưởng kết luận.
- **Giới hạn còn tồn tại**: đã thừa nhận đúng, nhưng năng lực hoặc bằng chứng mà reviewer lo ngại vẫn chưa có.
- **Chưa xác minh hết**: chưa đủ kiểm tra để kết luận đã đóng.

Lưu ý phiên bản: `paper/jtit/main.pdf` còn nội dung cũ, không có E6/E7. `paper/jtit/main.tex` có E6/E7 nhưng Introduction và Conclusion khác bản nộp lại. Bản nộp lại mới có RQ1–RQ3 và kết luận viết lại theo cơ chế. Đánh giá dưới đây không áp dụng nguyên trạng cho PDF cũ.

## Kết luận chính

Reviewer 1 gặp vấn đề về khả năng đánh giá nghiên cứu: không xem được code, không rõ protocol, không rõ vai trò dữ liệu và không thấy câu hỏi khoa học. Bộ nộp lại xử lý phần lớn những nguyên nhân này.

Reviewer 2 nghi ngờ tính thực tế và phạm vi lợi ích: thuật toán có được hưởng nhãn sớm không thực tế, hiệu quả có chủ yếu do quyền tiếp cận nhãn, chi phí có bị đơn giản hóa, và phương pháp có chỉ hoạt động cho cụm attack lớn? Bộ nộp lại có các đối chứng và sensitivity trực tiếp, nhưng chưa biến giả định về analyst thành bằng chứng triển khai thật và chưa khắc phục phát hiện attack nhỏ.

Vì vậy, không nên tuyên bố tất cả lo ngại đã được giải quyết. Có đủ bằng chứng để trình bày một nghiên cứu triage có analyst, dưới lịch nhãn và chi phí mô phỏng, với đánh đổi FPR–recall. Chưa có đủ bằng chứng cho tính khả thi SOC thực tế hoặc khả năng phát hiện phổ quát.

## Reviewer 1

Số thứ tự dưới đây theo chín Major remarks trong thư gốc. Các Suggestions lặp lại được đối chiếu vào cùng hàng.

| Ý kiến | Vì sao reviewer lo | Bộ nộp lại đã làm gì, vị trí | Đánh giá |
|---|---|---|---|
| R1.1, thiếu code cho reviewer; Suggestions 2 | Không thể kiểm tra ngân sách, leakage và tính đúng của thực nghiệm nếu chỉ hứa công khai sau review. | Data and Code Availability, trang 8, chỉ rõ archive ẩn danh đi kèm; archive có implementation, builders, snapshots, audit và script tái tạo bảng. Đã kiểm tra checksum và chạy lại script từ archive, xem phần kiểm chứng. | **Đã xử lý ở cấp artifact cục bộ.** Chưa xác minh artifact đã được đính kèm hệ thống tạp chí; chưa huấn luyện lại toàn benchmark từ traffic gốc. |
| R1.2, data stream hay time series; Suggestions 1 | Cách biểu diễn quyết định thông tin nào có sẵn và loại bài toán đang giải. | §5.1, trang 3, giải thích quyết định phân loại flow theo thứ tự đến và khả dụng nhãn; không phải dự báo một đại lượng traffic tương lai. | **Đã xử lý phần định nghĩa.** Dữ liệu vẫn có phụ thuộc thời gian; gọi là stream không tự loại bỏ phụ thuộc này. |
| R1.3, held-out không rõ có phù hợp stream; Suggestions 1 | Nếu trộn train/test hoặc dùng nhãn tương lai, số đo có thể quá lạc quan. | §3 và §5.4, trang 2 và 4, nêu predict trước, delayed update sau; preprocessing fit warm-up; điều kiện sub-window chỉ query prefix và cảnh báo suffix. Có prospective h≥1. | **Đã xử lý phần mô tả protocol.** Không phải chứng nhận toàn bộ code không có lỗi. Thống kê còn hạn chế, xem bên dưới. |
| R1.4, dev và held-out không rõ | Không biết kết quả có được dùng chọn cấu hình hay chưa. | Tab. 2 và §5.1 phân vai từng dataset; §5.4 giải thích held-out là không dùng chọn cấu hình, vẫn update tuần tự khi đánh giá; corrected CIC là sensitivity của cùng capture. | **Đã xử lý định nghĩa; giới hạn độc lập còn.** §7.1 thừa nhận các vòng held-out sau diễn ra khi đã thấy kết quả trước. Không coi các vòng đó là confirmation hoàn toàn mới. |
| R1.5, literature review quá ngắn | Không thấy khoảng trống so với delayed learning, active learning và cluster triage. | §2 gồm delayed labels/security, cluster labelling/triage và evaluation; phân biệt hierarchical sampling, ILAB, DeepCASE, INSOMNIA. | **Đã xử lý đáng kể trong phạm vi nội dung.** Không thực hiện lại citation verification toàn bộ ở lượt này. Có lỗi chữ mới “random percentage points” ở §2.2 cần sửa. |
| R1.6, thiếu reference methods, mục đích khó hiểu; Suggestions 4–5 | Không biết gain đến từ learner, nhãn sớm, clustering hay verification rule. | §5.2 có cùng fast access cho uniform, kNN, hierarchical, representative, purity; có AOC/CND/SOUL adapters, HAT/GBDT; E6 so timing/cost chung; E7 và suffix audit tách propagation khỏi query/update. | **Đã xử lý đáng kể, còn một phần về diễn giải nhân quả.** SOTA là bản chuyển thể, không phải native reproduction. E7 so delayed-uniform với early-purity nên đồng thời đổi query policy và label timing; chưa phải đối chứng chỉ thay thời điểm nhãn. |
| R1.7, lặp Abstract/body/Conclusion | Lặp số liệu làm mờ thông điệp và kéo dài bài. | Abstract trang 1 tập trung một trade-off; Conclusion trang 8 nói cơ chế và giới hạn; sweep chuyển sang supplement. | **Đã xử lý phần lớn.** Một số đoạn Results vẫn đọc khá nhiều số. |
| R1.8, không có research questions/new insight; Suggestions 3 | Chênh F1 không tự cho biết tri thức mới là gì. | Introduction trang 1 có RQ1 nhãn sớm, RQ2 verification rules cùng cost/timing, RQ3 điều kiện làm hiệu quả thay đổi. Conclusion phân biệt early verification, propagation và recall cost. | **Đã xử lý rõ trong bản nộp lại.** Không nên kết luận thiếu RQ khi chỉ đọc `main.tex` hoặc PDF cũ. |
| R1.9, giống technical report; Suggestions 4 và 6 | Nhiều bảng nhưng ít trả lời vì sao kết quả xảy ra và ai được hưởng lợi. | RQ, matched controls, negative CIDDS result, small-group analysis và limitations bổ sung giải thích cơ chế. | **Một phần.** Hướng bài đã rõ hơn, nhưng còn nhiều đoạn kể số và novelty cần giữ hẹp ở triage/verification, không mở rộng thành thuật toán NIDS mới tổng quát. |

### Yêu cầu thống kê của Reviewer 1

§5.4 lấy trung bình năm model seeds trong từng stream, rồi cho chín stream trọng số bằng nhau; nêu rõ đây là so sánh mô tả từ ba nguồn. Điều này tránh coi mọi seed là một deployment độc lập. Tuy nhiên E6/E7 không có khoảng bất định trong bảng chính; `statistical_tests.json` của hai suite không chứa test results. §6.3 vẫn dùng “equivalent ... posterior 1.0” nhưng §5.4 bản nộp hiện tại không giải thích Bayesian test/ROPE tương ứng. Đánh giá **một phần**, cần bổ sung phương pháp và đơn vị cho posterior hoặc bỏ cách gọi equivalence nếu chỉ giữ so sánh mô tả. Không tự kết luận test chưa từng được chạy từ việc file E6/E7 trống.

## Reviewer 2 — các lo ngại khoa học

| Ý kiến gốc | Vì sao reviewer lo | Bằng chứng đã thêm | Đánh giá |
|---|---|---|---|
| Một window, một budget, một delay | Kết quả có thể chỉ đúng tại một cấu hình thuận lợi. | Supplement S1: bulk delay 0/1/2/5/10; S2: fast availability 0.25/0.50/0.75; S3: window 1,024/2,048/4,096/8,192, theo budget/window và budget/flow; S4: fast budget và K. | **Đã xử lý yêu cầu sensitivity.** Có ô chưa chạy và rounding delay, được công khai; không suy ra đã phủ mọi cấu hình thực tế. |
| 16 nhãn ngay lập tức không được chứng minh khả thi | Nếu analyst không kịp, gain same-window không áp dụng. | E6 query nửa đầu, chỉ cảnh báo nửa sau; prospective h≥1; Abstract và §7.1 nói rõ turnaround mô phỏng. | **Một phần.** Đã kiểm tra nonzero latency, nhưng chưa đo analyst thật; nửa flow sequence không đồng nghĩa nửa wall-clock time. |
| Chi phí mỗi verdict không bằng nhau | Equal number of labels không bảo đảm equal analyst effort. | E4/E6 cost units; E6 đặt cost 2 gần decision boundary, 1 ở nơi khác; hard cap 16; công khai số verdict thực nhận. | **Một phần.** Đã bỏ giả định cost đồng nhất trong đối chứng; quan hệ model uncertainty–analyst effort vẫn là giả định mô phỏng. |
| Gain có thể do nhãn sớm hơn là phương pháp | So purity có fast lane với learner chỉ có delayed labels sẽ gộp hai lợi ích. | E6 cùng timing/cost giữa các verification rules; E7 no-propagation control; E6 suffix audit giữ queries và updates cố định khi loại added alarms. | **Đã xử lý đáng kể.** Đối chứng propagation rõ; riêng “timing-only effect” chưa được cô lập do E7 cũng đổi query policy. Không cộng hiệu ứng E6 Linux với E7 Windows. |
| Claims lấy từ sweeps/snapshots không hiện trong bài | Không kiểm tra được số trong prose hoặc không biết đó có phải kết quả chính thức. | Supplement S1–S9, snapshots, số runs/cell và hai script tái tạo. | **Đã xử lý phần lớn.** Các số chính E6/E7 và bảy sweep/family tables tái tạo đúng. Chưa rà lại mọi con số của mọi bảng cũ. |
| K cố định và nhạy, không có cách chọn cho stream mới | K lựa chọn sai có thể bỏ lỡ attack hoặc tăng false alarm. | S4 có K=2/4/8/16/32 và adaptive K dùng features/budget; §6.2 nêu adaptive thấp hơn fixed trung bình 0.54 điểm phần trăm F1. | **Một phần.** Có cơ chế chọn và có kết quả; chưa chứng minh adaptive đáng tin hơn trên capture hoàn toàn chưa thấy. Fixed K=8 vẫn là principal configuration. |
| Rare attacks không thành cụm riêng sẽ bị bỏ sót | Pooled F1 có thể che thất bại ở attack quan trọng nhưng ít flow. | §6.2 CTU noisy: recall 14.2% cho nhóm 1–9 flow, 47.2% cho ≥200; S7: FTP/SSH-Patator purity recall 0%; §7.1 giới hạn small/slow/heterogeneous attacks. | **Giới hạn còn tồn tại, đã báo cáo trung thực.** Phân tích không đồng nghĩa đã sửa năng lực phát hiện. |
| Runtime không có thiết bị; analyst minutes chỉ là assumed | Không thể đánh giá chi phí máy và khả thi vận hành. | §4.3, trang 3: EPYC 7413, một CPU thread/run, noisy purity khoảng 0.100 s/window trên 45 run; hardware JSON; §6.10 gọi minutes/verdict là minh họa và nói chưa đo. | **Đã xử lý runtime máy; analyst feasibility còn thiếu.** Không dùng 0.100 s/window để chứng minh analyst đáp ứng kịp. |
| Đây là supervised human-in-the-loop, chưa phải tự phát hiện attack chưa thấy | Nhãn của analyst là đầu vào quyết định, không phải bằng chứng model tự nhận biết zero-day. | Abstract dùng “Supervised”; RQ và Introduction đặt bài toán incident triage; §3 tách queried và scored flows. | **Đã xử lý định vị phần lớn.** Cần giữ cách diễn giải này xuyên suốt khi viết response. |

## Reviewer 2 — mười yêu cầu trình bày

| Suggestions | Tình trạng trong bộ nộp lại |
|---|---|
| 1. “Learned” → “Supervised” | **Đã xử lý** ở Abstract. |
| 2. Định nghĩa Same-Window và certification | **Đã xử lý** ngay Introduction, trang 1; §4.3 nói bound từng cluster, không phải toàn window và không bao phủ correlated errors. Đây là bảo đảm xác suất có điều kiện, không phải cam kết không sai. |
| 3. Abstract ít mechanics và ít số | **Đã xử lý phần lớn**: ý tưởng, một FPR–recall contrast, điều kiện và giới hạn. |
| 4. Lạm dụng “we” | **Đã giảm đáng kể** ở Abstract/Introduction; chưa áp quota đếm từ cho cả bài. |
| 5. Introduction tập trung motivation/gap/contribution | **Đã xử lý phần lớn**: hiện có vấn đề, rủi ro propagation và RQ, không còn khối dài liệt kê kết quả/cơ chế như bản gốc. |
| 6. “points”, “undecided”, “lane” khó hiểu | **Một phần**: dùng percentage points và bỏ “undecided”, giải thích labels. Có lỗi sửa hàng loạt mới ở trang 1: “labels random percentage points in the nodes” phải là “labels random points ...”. Vấn đề equivalence/posterior chưa giải thích cũng còn. |
| 7. Decimal alignment, half-range và nhấn best results | **Một phần**: đã xem trực quan trang 6, bảng đọc được; half-range vẫn thiếu ở một số hàng/ô, chưa giải thích đầy đủ là bằng 0 hay không có. Không có bằng chứng đã chuẩn hóa decimal alignment toàn bộ. Bold best là gợi ý, không bắt buộc trong bảng nhiều trade-off. |
| 8. Gộp subsection quá ngắn | **Đã xử lý một số phần**: gộp vào §3.1/3.2 và protocol paragraphs; không khẳng định toàn bộ cấu trúc đã tối ưu. |
| 9. Thick grey figure borders | **Chưa xác minh hết mọi hình**. Đã xem trang 1/4/6, không suy ra tất cả figure đã sửa. |
| 10. Figure trùng bảng và prose kể quá nhiều số | **Đã xử lý một phần**: Fig. 2 hiện là certificate audit, phần sweep/operations chuyển supplement; một số Results vẫn kể nhiều số. |

## Kiểm chứng thực hiện trong lượt đánh giá

1. Đọc nhận xét thật, bản nộp lại trang 1–8 và phụ lục sensitivity; xem ảnh render các trang 1, 4, 6.
2. Archive `JTIT_R1_anonymous_reproducibility.zip` có 172 entries; kiểm tra 171 dòng SHA256SUMS, không mismatch.
3. Giải nén vào thư mục tạm, chạy chính hai script trong archive bằng Python standard library. Cả hai exit 0.
4. Chín bảng tái tạo byte-identical với các bảng tương ứng ở `paper/jtit/tables/`: E6 pairs, E7 controls, delay, design, family, group, latency, subtype, window.
5. Snapshot JTIT R1 có 15,105 hàng; E6 có 270, E7 có 90; không trùng khóa `(dataset, stream_seed, model_seed, condition)` trong từng snapshot. Đây không phải kiểm tra tất cả expected cells đã đủ.
6. Tính độc lập từ E6 CSV, gộp paired model differences theo stream: noisy purity so representative ΔF1 +12.12211, ΔFPR −12.00097, Δrecall −6.08435 điểm phần trăm; so majority lần lượt +0.91084, −0.95870, −1.46914. Khớp Tab. 3 khi làm tròn.
7. Từ E7 CSV: ΔF1 +6.80990, ΔFPR +0.01948, Δrecall +11.42218 điểm phần trăm. Khớp Tab. 4.
8. Truy cập được public GitHub repository qua web. DOI/Zenodo không truy cập được bằng web tool ở lượt này; không kết luận archive Zenodo đã đầy đủ/cập nhật. Archive ẩn danh cục bộ đã kiểm tra như trên.

Không chạy lại training, không kiểm tra native fidelity của mọi SOTA adapter, không đo analyst, không xác nhận tạp chí đã nhận bộ file. Không sửa manuscript hoặc code trong lượt đánh giá.

## Những điểm cần đóng trước khi tuyên bố đã trả lời đầy đủ

- **Reviewer access**: bảo đảm PDF mới, supplement và archive ẩn danh đúng phiên bản được đính kèm cùng nhau. Không gửi nhầm `main.pdf` cũ.
- **Diễn giải E7**: gọi đây là lợi ích của early-verification policy so delayed-uniform. Nếu muốn khẳng định riêng hiệu ứng thời điểm nhãn, thêm delayed control giữ cùng query policy/schedule; chưa chạy đối chứng đó trong lượt này.
- **Thống kê**: bổ sung uncertainty phù hợp với phụ thuộc stream/capture và giải thích posterior/ROPE, hoặc thu hẹp toàn bộ câu equivalence về mô tả chênh lệch.
- **Khả thi thực tế**: giữ kết luận trong môi trường mô phỏng. Để đóng lo ngại triển khai, cần bằng chứng turnaround/cost từ analyst hay workload thực, gồm queueing và availability theo wall-clock.
- **Attack nhỏ**: giữ negative results nổi bật. Nếu chỉ báo cáo phạm vi áp dụng thì có thể trả lời reviewer trung thực; nếu vẫn hứa phát hiện rare/slow/heterogeneous attacks thì cần cơ chế và bằng chứng mới.
- **Biên tập**: sửa “random percentage points”, làm rõ missing half-ranges, thống nhất nguồn manuscript và bản build.

Các việc trên là khuyến nghị từ đánh giá, không phải yêu cầu tác giả phải thực hiện thêm mọi thí nghiệm. Việc thu hẹp claim đúng với bằng chứng có thể là câu trả lời phù hợp cho một giới hạn không nằm trong mục tiêu bài.
