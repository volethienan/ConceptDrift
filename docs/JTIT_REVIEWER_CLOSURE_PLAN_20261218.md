# Đề xuất đóng các điểm còn mở của hai reviewer JTIT

Ngày lập: 18/12/2026. Căn cứ: `JTIT_REVIEWER_RESOLUTION_AUDIT_20261218.md`, nhận xét thật trong `Jtit_reviewer.txt`, bộ nộp lại ẩn danh, và các hàm đã kiểm tra trong `run_jtit_revision.py`, `verified_propagation.py`, `make_jtit_e6_e7_tables.py`.

Đây là đề xuất thiết kế và sửa bài, chưa phải kết quả đã thực hiện. Dùng thêm skill `experimental-design` cùng revision-coach và scientific-critical-thinking để xác định đối chứng, đơn vị bằng chứng và điều kiện đóng từng điểm.

## Mục tiêu và nguyên tắc

Đóng một nhận xét có thể bằng bổ sung bằng chứng, sửa diễn giải sai hoặc chứng minh phạm vi áp dụng phù hợp. Không đồng nghĩa phải thắng mọi baseline hay loại bỏ mọi giới hạn. Nếu mục tiêu là thật sự khắc phục năng lực yếu với attack nhỏ và chứng minh vận hành thực tế, cần các gói thí nghiệm tương ứng bên dưới; viết lại limitations không hoàn thành hai mục tiêu đó.

Không thể hứa reviewer sẽ chấp nhận, cũng không thể đặt điều kiện chỉ công bố khi kết quả thuận lợi. Mọi thử nghiệm mới phải giữ cả negative results.

## 1. Tách label timing, query policy và propagation

**Điểm còn mở:** E7 đổi cả uniform delayed queries và early purity queries. Purity có adaptive stopping/splitting theo nhãn, nên hai hệ thống với thời điểm nhãn khác nhau không tự giữ nguyên truy vấn.

### Thí nghiệm cơ chế có lịch truy vấn cố định

- Tạo trước lịch chọn ứng viên theo từng window bằng features khả dụng, RNG và một bộ chọn tham chiếu độc lập với các nhánh được so sánh. Không dùng nhãn thật, attack subtype hoặc kết quả của nhánh đánh giá để tạo lịch này.
- Dùng cùng IDs, thứ tự, chi phí, noisy verdicts và bulk queries cho hai nhánh. Chỉ đổi thời điểm learner được nhận cùng verdicts: early hoặc delayed. Không propagation trong cả hai nhánh.
- Với clustered schedule, chọn partition từ features của prefix và lấy sẵn uniform draws; không adaptive stop theo nhãn. Đây là thí nghiệm cơ chế, không gọi nó là chạy nguyên vẹn adaptive-purity.
- Các bản sao learner bắt đầu cùng warm-up/model state. Noise được gắn theo flow ID và replicate, không theo thứ tự RNG mà mỗi nhánh tiêu thụ. Không để nhánh delayed nhìn nhãn tương lai hoặc flags tiết lộ verdicts.
- So trên cùng suffix/future decision set, cùng thời điểm dự đoán. Công khai các nhãn early chỉ tác động tới update sau khi chúng thực sự về. Với update ở cuối window như hiện tại, hiệu ứng early training phải đo ở window sau, không gán vào base predictions đã tạo trước đó.
- Lặp với hai selector feature-only đã định trước: uniform và cluster-stratified. Chênh early–delayed trong mỗi selector trả lời effect of availability trên cùng tập nhãn. Tương tác cho biết hiệu ứng đó phụ thuộc cách chọn mẫu hay không.

### Đối chứng cho toàn bộ chính sách và propagation

- Giữ E6/E7 như so sánh policy, diễn giải đúng phạm vi.
- So propagation bật/tắt trên cùng log của một policy; giữ query/update cố định. Suffix-confusion reversal hiện có phù hợp khi alarms không đi vào training; kiểm tra điều kiện này trước khi áp dụng cho biến thể mới.
- Thêm comparison rules trên cùng partition, cùng complete draw log và budget: one-label, majority, unanimity. Các labels đã thu nhưng rule không dùng vẫn phải tính chi phí. Báo đây là rule-only control; không thay thế evaluation thực tế trong đó adaptive policies có thể dùng ngân sách khác nhau.
- Chạy các nhánh cần so trực tiếp trong cùng environment. Không cộng effect sizes từ hai môi trường để suy ra total gain.

**Điều kiện đóng:** có bảng timing-only, policy-level và propagation-only riêng; cùng scored IDs; ledger xác nhận truy vấn/chi phí/verdicts khớp ở thí nghiệm cố định; mọi label có availability timestamp. Kết quả nhỏ hoặc âm vẫn trả lời được nguyên nhân.

**Quy mô:** pilot cục bộ một stream và hai seeds để kiểm tra invariants. Đây là smoke, không là evidence chính. Sau đó 2 selectors × 2 timings × 3 nguồn × 3 streams × 5 model seeds = 180 runs trên các nguồn hiện có để phân tích cơ chế. Nếu thay cấu hình, kết quả trên các nguồn này là development/sensitivity, không phải unseen confirmation.

## 2. Chuyển giả định analyst thành một phép đánh giá vận hành

**Điểm còn mở:** tau theo vị trí flow và cost=1/2 chưa cho biết nhãn có kịp về trong thực tế.

### Replay theo thời gian sự kiện

- Dùng thời điểm flow record và features hoàn tất, không chỉ flow start, để xác định lúc có thể ra quyết định. Nếu thiếu timestamps đáng tin, ghi rõ dataset đó không kiểm chứng được wall-clock same-window.
- Log query_created, service_started, verdict_returned, alert_issued và features_available. Verdict chỉ được dùng từ verdict_returned trở đi; không sửa hồi tố thành online detection các flow đã kết thúc.
- Có hàng đợi, năng lực analyst hữu hạn, thời gian phục vụ biến thiên, ca nghỉ, overtime và deadline. Fast lane được ưu tiên trong nguồn lực hữu hạn; bulk labels cũng tiêu tốn công sức, không là nguồn lực miễn phí.
- Các phương pháp dùng cùng tổng analyst-minutes/ca và cùng cơ chế ưu tiên. Nếu cần thêm nhân lực cho fast lane, báo số tăng đó như một điều kiện của phương pháp.
- Khi chưa kịp hoàn thành verification, giữ base decision hoặc chuyển prospective use; không tự cấp verdict tại cuối window.

### Pilot với người thật

- Analyst nhận cùng loại evidence packet ở mọi phương pháp: flow context, metadata và các log thực sự có thể thu thập. Ẩn nhãn ground truth và tên phương pháp. Nếu benchmark không có đủ bằng chứng cho một verdict đáng tin, không dùng việc đọc nhãn có sẵn như phép đo analyst effort.
- Ghi thời gian xử lý, độ đúng/sai, abstention, loại case và kinh nghiệm analyst. Lấy cả ca dễ/khó, benign, low-volume, look-alike và các case chưa xác định được.
- Randomize/counterbalance thứ tự; tránh một analyst nhìn lại cùng case rồi nhớ đáp án. Analyst, session và case là các cấp phụ thuộc, không đếm mọi click là quan sát độc lập.
- Pilot dùng để đánh giá tính khả thi và ước lượng độ biến thiên. Quy mô confirmation được quyết định theo mục tiêu precision sau pilot; không gán một số analyst nhỏ thành chứng minh tổng quát.
- Dùng phân phối service time/error/abstention ước lượng từ pilot trên phần training/calibration; đánh giá phần session/case giữ lại. Báo cả sensitivity khi workload nặng hơn.

**Đầu ra:** recall và FPR theo analyst-minutes, time-to-first-alert theo phút, deadline-miss rate, backlog, workload/ca và fraction verdicts returned in time. Nêu cả vùng tải mà fast lane hết hiệu quả.

**Điều kiện đóng:** có bằng chứng đo thực tế cho lịch nhãn được dùng và replay hàng đợi không vượt nguồn lực. Nếu chưa có analyst/evidence packets, chỉ đóng được claim mô phỏng, chưa đóng được claim triển khai thực tế. Phần này cần nguồn lực bên ngoài repo.

## 3. Cải tiến khả năng bao phủ attack nhỏ mà giữ nguyên ý nghĩa certificate

**Chẩn đoán từ code:** scheduler ưu tiên cluster lớn, bỏ cluster nhỏ hơn min_cluster=10, và bỏ cụm ngay khi screening draw là benign. Các lựa chọn này ưu tiên attack dense và lớn. Đổi K đơn thuần chưa xử lý đủ.

### Hai thay đổi có thể thử riêng và kết hợp

1. **Scheduling bao phủ nhóm nhỏ:** chia ứng viên theo strata kích thước/mức độ atypical xác định từ features, phân lượt giữa strata thay cho luôn largest-first. Có thể thử hierarchical feature partition cho nhóm trộn, với min-size phụ thuộc khả năng có r uniform draws và còn ít nhất một unqueried member. Không dùng subtype thật để xếp lịch.
2. **Ngân sách khám phá:** thử dành một phần nhỏ, ví dụ 4/16 cost units, cho ứng viên nhỏ/khác biệt và phần còn lại cho certification. Giá trị 4 là cấu hình ứng viên trên dev, chưa phải mức đã chứng minh tốt. Không thêm ngân sách ngoài tổng giới hạn. Những verdicts này hỗ trợ discovery và future learning; một nhãn đơn lẻ không cho phép truyền thành certified cluster.

Dùng ablation 2×2 (scheduler cũ/mới × reserve tắt/bật) để biết thành phần nào tác dụng. Khởi đầu giữ r=4, epsilon/delta và learner như cũ. Không giảm r xuống một nhãn rồi tiếp tục gọi là cùng certificate. Các draws tính cho bound vẫn uniform không hoàn lại trong candidate set đã hình thành; mọi biến thể đổi membership hoặc reuse labels phải kiểm tra lại giả định và audit.

Với singleton hoặc nhóm quá nhỏ, có thể chỉ có analyst discovery mà không còn unqueried flow để đánh giá propagation. Báo discovery riêng, không tính queried flows thành điểm dự đoán đúng trong unqueried recall. Không hứa bắt được attack có features không phân biệt được với benign dưới ngân sách hữu hạn.

**Chỉ số:** recall từng family; macro-average qua families có support; detection/latency theo burst; nhóm 1–9, 10–49, 50–199, ≥200 flows; false groups/ca; FPR và analyst cost. Phân biệt low-volume, low-prevalence và slow attack vì chúng không đồng nhất. Có support=0 phải ghi NA.

**Điều kiện đóng năng lực:** biến thể cải thiện nhóm nhỏ trên confirmation chưa dùng chọn thiết kế, đồng thời nằm trong các ngưỡng tăng FPR/cost và giảm recall tổng đã định trước theo nhu cầu vận hành. Ngưỡng không chọn sau khi thấy test. Nếu không đạt, giữ kết luận phương pháp phục vụ dense bursts và báo thất bại của cải tiến; không đánh dấu đã sửa rare-attack detection.

## 4. Chọn K cho stream mới và bảo toàn công bằng chi phí

- Giữ adaptive-K hiện có làm ứng viên, không đổi tên thành phương pháp đã được xác nhận tốt hơn fixed-K.
- So fixed-K chọn trên dev, adaptive elbow hiện tại và một quy tắc đơn giản feature-only đã định trước. Mọi variant dùng cùng learner, cost cap và model seeds.
- Quy tắc K phải xét cả số candidate và khả năng hoàn thành confirmation theo chi phí. Công thức dùng label count không tự đảm bảo đủ cost units khi verdict có giá khác nhau. Khi thiếu budget, test có thể bỏ dở; không chọn lại chỉ những flow rẻ để làm mẫu certificate.
- Công khai K_t, số cluster bỏ vì nhỏ, số test dang dở, screening/confirmation/discovery cost và mức lợi ích tương đối so với fixed-K. Chọn rule/threshold trên dev; nếu so nhiều rule phải tính đó là selection.
- Đánh giá trên nguồn chưa dùng để thiết kế adaptive rule. Tăng seed trên capture cũ chỉ giúp đo ổn định thuật toán.

**Điều kiện đóng:** rule hoàn chỉnh có thể áp dụng chỉ từ features/budget trên nguồn mới, hiệu quả và failure cases được báo cáo. Không bắt buộc adaptive thắng fixed ở mọi dataset; nếu thua cần nói rõ giới hạn.

## 5. Sửa thống kê, held-out và độc lập của bằng chứng

- Ghi rõ estimand: trung bình chênh giữa các benchmark hiện có hay khả năng áp dụng sang capture/site mới. Hai câu hỏi không có cùng đơn vị độc lập.
- Pair bằng dataset/capture, stream và model seed; trung bình model seeds trong stream trước khi tóm tắt. Seed variability là biến thiên thuật toán, không là thêm deployments.
- Báo effect size từng capture, phân bố/range stream effects và leave-one-source-out sensitivity từ dữ liệu hiện có. Khoảng bất định có điều kiện trên capture phải được ghi nhãn như vậy. Không bootstrap 45 run độc lập để tạo CI generalization.
- Với đủ independent captures mới và thiết kế sampling hợp lý, có thể dùng resampling theo capture, giữ pairing và cấu trúc lồng bên trong. Chỉ ba nguồn hiện tại làm inference giữa nguồn yếu; bootstrap không bù được thiếu replication.
- Chọn primary comparison/outcome trước confirmation, ví dụ purity–majority trên FPR kèm recall/cost; giữ các comparison còn lại là secondary và xử lý multiplicity nếu làm suy luận nhiều phép thử.
- Bỏ câu Bayesian equivalence chưa có method khỏi bản mô tả hiện tại, hoặc khôi phục đầy đủ model, unit, prior, ROPE và phạm vi suy luận. Không dùng posterior làm tròn 1.0 như sự chắc chắn tuyệt đối.
- Dùng nguồn/capture chưa từng được xem cho confirmation. Một capture mới là thêm một replication, không tự chứng minh tổng quát. Số capture cần có được tính từ variability và precision mục tiêu, không chốt tùy tiện là 3 hay 5 đủ.
- Chốt variant, preprocessing, budget, thresholds và analysis trước khi mở confirmation. Không tune lại từ confirmation rồi vẫn gọi kết quả đó là untouched held-out. Dùng chronological/group split trong development; không random flow CV làm đứt phụ thuộc thời gian.

**Điều kiện đóng:** bảng chính có effect size và uncertainty đúng cấp, protocol phân biệt development/post-review/confirmation, mọi equivalence claim có cơ sở hoặc đã bỏ.

## 6. Xác minh đối chứng và mọi số liệu xuất hiện trong bài

- Lập bảng adapter fidelity: source version/commit, khác biệt với native method, supervision, memory, preprocessing, threshold selection và cost.
- Với adapter ảnh hưởng kết luận, kiểm tra native reproduction hoặc tối thiểu invariants và một published setting có thể tái tạo. Nếu thiếu điều kiện tái tạo, công khai giới hạn; không dùng adapter thua nhiều để kết luận native method yếu.
- Primary evidence của verification vẫn dựa vào cùng backbone, same-access controls. Đặt bảng adapter như robustness context phù hợp.
- Lập number-to-artifact manifest: mỗi số trong prose/table/figure có source snapshot, filter, denominator, aggregation và script. Kiểm tra cả historical tables, không chỉ chín bảng vừa tái tạo.
- Mỗi ô có n streams/models/support; thiếu uncertainty do chưa chạy ghi rõ, bằng 0 do rounding ghi 0.000 theo precision công bố. Missing không biến thành zero.

**Điều kiện đóng:** reviewer truy nguyên mọi kết quả được viện dẫn; baseline claims không vượt fidelity đã kiểm chứng.

## 7. Viết lại luận điểm và hoàn thiện bản trình bày

- Giữ ba RQ, mỗi phần Results trả lời một RQ bằng kết luận cơ chế, một bằng chứng chính và điều kiện thất bại. Chuyển listing dài sang supplement.
- Phân biệt rõ supervised triage, early learning và alert propagation. Không gọi analyst-confirmed discovery là model tự phát hiện zero-day.
- Ghi certificate là xác suất chấp nhận sai trên từng test, có điều kiện theo sampling/label model. Correlated errors, true-label FPR và whole-window error không tự được bảo đảm bởi bound đó. Nếu muốn window-level guarantee, cần thiết kế alpha allocation/test bound và tính lại budget/recall; đây là mở rộng riêng, không bắt buộc để trả lời reviewer nếu phạm vi hiện tại rõ.
- Sửa “random percentage points”; rà các phép thay thế points/lane; thống nhất phần trăm và điểm phần trăm.
- Dùng decimal alignment, cùng quy ước half-range/CI, giải thích missing. Không đánh dấu “best” trên các phương pháp không cùng label access hoặc bỏ qua FPR–recall trade-off.
- Render toàn bộ PDF và supplement, kiểm tra grey borders, duplication, chú thích, symbol, độ đọc được và cross-reference. Ảnh/trích text một vài trang chưa đủ đóng việc này.

**Điều kiện đóng:** Abstract → RQ → experiment → result → Conclusion khớp nhau; toàn bộ yêu cầu biên tập có vị trí sửa và visual check.

## 8. Một nguồn manuscript và gói tái lập reviewer dùng được

- Chọn một canonical manuscript source; các bản named/anonymous/template/supplement được sinh từ đó. Đưa PDF cũ ra khỏi đường dẫn có thể bị chọn nhầm và ghi rõ vai trò bản lưu; không xóa tùy tiện bản của tác giả.
- Build trong thư mục sạch, chạy script tái tạo bảng, xác minh manifest/checksum, kiểm tra không lộ danh tính trong gói anonymous.
- Phân biệt environment lịch sử, E6, E7. Cung cấp lock hoặc environment recipe tương ứng từng nhóm kết quả; không gán lock cũ là chính xác cho mọi suite.
- Reproduce một paired smoke từ archive trên môi trường sạch với dữ liệu mẫu có thể chia sẻ, có thể dùng synthetic fixture và ghi đúng phạm vi. Full real-data reproduction vẫn cần traffic gốc; chỉ ra nguồn, schema và lệnh preparation.
- Kèm response-to-reviewers ánh xạ từng ý kiến thật đến page/section/table/artifact. Không ghi “resolved” cho analyst study hoặc rare-attack improvement khi chưa có kết quả.
- Đính kèm đúng PDF, supplement, archive và response vào hệ thống journal; xác minh quyền truy cập reviewer. Tạo package cục bộ không chứng minh bước này đã xong.

**Điều kiện đóng:** bộ file nhất quán, reviewer mở được và tái tạo được các kết quả trong phạm vi đã công bố; có bằng chứng đính kèm journal khi thực hiện bước gửi.

## Trình tự triển khai đề xuất

| Đợt | Công việc | Đầu ra để quyết định bước tiếp |
|---|---|---|
| 1, dùng kết quả sẵn có | Sửa diễn giải E7, thống kê, manuscript source, fidelity/number manifest và lỗi chữ | Bản manuscript + response có thể kiểm tra; không cần full training mới |
| 2, pilot cục bộ | Fixed-query timing control; rare-coverage 2×2; adaptive-K diagnostics; causal availability checks | Code đúng invariants, chi phí/mỗi run đo được; chỉ là pilot |
| 3, benchmark development | Đánh giá các ứng viên hạn chế, cùng label cost/access, giữ negative results | Chọn hoặc loại variant trên dev; không tìm tiếp vô hạn trên held-out |
| 4, nguồn lực ngoài repo | Analyst pilot, event-time workload, nguồn/capture mới | Service-time evidence, feasibility region, confirmation data |
| 5, confirmation | Chạy cấu hình đã chốt trên nguồn mới, phân tích đúng cấp | Bằng chứng mới về adaptive K/rare coverage/khả thi; hoặc giới hạn được xác định rõ |
| 6, hoàn thiện | Response đầy đủ, PDF/supplement/package, reviewer access | Bộ nộp lại nhất quán với bằng chứng thực có |

Chưa có runtime pilot mới nên không ước lượng giờ server hay hứa lịch hoàn tất. Không cần chạy lại toàn bộ lưới cũ nếu không thay phần liên quan; các số có thể bị ảnh hưởng bởi thuật toán mới phải tạo và phân biệt lại.

## Ma trận bao phủ nhận xét còn mở

| Nhóm lo ngại | Gói xử lý |
|---|---|
| R1 reproducibility/access | 6, 8 |
| R1 scientific contribution, technical-report style, RQ | 1, 7 |
| R1 statistics, held-out independence | 5 |
| R1 baseline completeness/correctness | 1, 6 |
| R2 unrealistic latency/cost | 2 |
| R2 gain due to early labels | 1 |
| R2 fixed K/new stream | 4, 5 |
| R2 rare/small attacks | 3, 5 |
| R2 unreported sweep numbers | 6, 8 |
| R2 terminology, tables/figures, repeated prose | 7, 8 |

## Nguồn phương pháp đã đối chiếu

- [Stream-based Active Learning with Verification Latency](https://arxiv.org/abs/2204.06822): thời gian xác minh hữu hạn, biến thiên hoặc chưa biết cần được đưa vào evaluation; không suy ra một lịch mô phỏng là đo thực tế.
- [scikit-learn, nested versus non-nested evaluation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html): tách selection và evaluation để tránh bias. Áp dụng theo capture/thời gian trong bài này, không copy random K-fold trên flows.
- [SciPy bootstrap](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html): paired resampling giữ cùng chỉ số cho các nhánh. Thư viện không tự quyết định cấp độc lập; hierarchical capture resampling cần được thiết kế riêng.

Các phương án thuật toán, số run và tiêu chí đóng ở trên là đề xuất cho dự án, chưa là kết quả được các nguồn bên ngoài xác nhận.
