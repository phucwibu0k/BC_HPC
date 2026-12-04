# Hình chèn vào báo cáo HPC

Các ảnh PNG và SVG đã xuất nằm cạnh file nguồn PlantUML. Dùng PNG để chèn trực tiếp vào Word hoặc SVG để giữ nét khi phóng to. Chú thích dưới hình đã có trong báo cáo.

| Vị trí | Tên file, chọn đuôi .png, .svg hoặc .puml | Nội dung |
|---|---|---|
| Hình 2.1 | hinh_2_1_tuan_tu | Vòng lặp tuần tự và lần gán nhãn cuối |
| Hình 2.2 | hinh_2_2_openmp | Chia vòng lặp và gộp tổng riêng của các luồng |
| Hình 2.3 | hinh_2_3_mpi | Phân phối ảnh, tổng hợp thống kê và thu nhãn giữa các rank |
| Hình 2.4 | hinh_2_4_cuda_co_so | Luồng dữ liệu CPU–GPU của bản CUDA cơ sở trong dự án |
| Hình 3.1 | hinh_3_1_cuda_theo_block | Kernel thử nghiệm gộp thống kê theo block trong Phụ lục A |

## Ảnh cần chụp và ảnh cần lấy từ tệp

| Vị trí | Cần lấy gì | Nội dung cần nhìn rõ |
|---|---|---|
| **Hình 4.1** | Chụp terminal sau khi in cấu hình máy bằng nhóm lệnh bên dưới. Có thể ghép hai ảnh chụp. | Tên CPU, số lõi và luồng, tên GPU, bộ nhớ GPU, driver, phiên bản GCC, MPI và CUDA. Phiên bản từ nvcc thể hiện Toolkit. |
| **Hình 4.2** | Chèn trực tiếp ba tệp gốc trong dự án. | **A** anh.png (1650 × 712), **B** 1410756.jpg (3840 × 2160), **C** anh2.jpg (5120 × 2160). Ghi mã ảnh và kích thước dưới từng ảnh. |
| **Hình 4.5** | Chụp phần **Clusterer output** của Weka hoặc terminal chạy lệnh Weka ở Phụ lục B. Dùng tập ARFF bốn điểm trong phụ lục. | Tên SimpleKMeans, SSE **62,5**, hai tâm có kênh R bằng **5** và **252,5**, mỗi cụm **2 điểm**. Thứ tự cụm có thể đảo. |
| **Hình 4.6** | Chèn trực tiếp ảnh gốc 1410756.jpg và ảnh phân đoạn PNG đã lưu, đặt cạnh nhau. | Cùng tỷ lệ và vùng ảnh. Ghi nhãn **Ảnh gốc** và **K-means, K = 8**. |
| **Hình 4.7** | Chụp terminal chạy cả bốn phiên bản trên **cùng ảnh B**. Có thể ghép hai ảnh chụp để chữ đủ lớn. | Giữ dòng lệnh và dòng kết quả có version, pixels, k, iterations, compute_ms, sse. Giữ thêm threads_requested, processes, block_size và kernel_ms khi có. |
| **Hình C.1** | Chụp bổ sung cửa sổ kết quả của ảnh C hoặc terminal chạy cấu hình khác. | Giữ tiêu đề cửa sổ hoặc dòng lệnh để nhận biết phiên bản, ảnh và cấu hình. |

Ảnh terminal ở Hình 4.7 là minh chứng của một lượt chạy. Các biểu đồ dùng trung vị ba lượt từ các bảng trong báo cáo.

### Hình 4.1. Lệnh in cấu hình máy

Chạy từ thư mục gốc dự án trên Linux.

```bash
source linux/env.sh  # Fish: thay bằng source linux/env.fish
lscpu | rg '^(CPU\(s\)|Model name|Thread\(s\) per core|Core\(s\) per socket|Socket\(s\)):'
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
g++ --version | head -n 1
mpiexec --version | head -n 3
"${CUDACXX:-nvcc}" --version | tail -n 2
```

Trong Fish, thay riêng lệnh kiểm tra CUDA bằng `"$CUDACXX" --version` sau khi nạp `linux/env.fish` trên máy này.

### Hình 4.6 và 4.7. Lệnh tạo ảnh kết quả và minh chứng

Lưu ảnh kết quả của bản tuần tự cho Hình 4.6. Chọn tên tệp đầu ra chưa tồn tại.

```bash
./linux/build/kmeans_sequential "1410756.jpg" --k 8 --iterations 100 --no-gui --output "B_kmeans_k8.png"
```

Chạy các lệnh sau để chụp Hình 4.7. Trong Fish, dùng dòng nạp môi trường ghi ở chú thích.

```bash
source linux/env.sh  # Fish: thay bằng source linux/env.fish
./linux/build/kmeans_sequential "1410756.jpg" --k 8 --iterations 100 --no-gui
./linux/build/kmeans_openmp "1410756.jpg" --k 8 --iterations 100 --threads 16 --no-gui
mpiexec -n 4 ./linux/build/kmeans_mpi "1410756.jpg" --k 8 --iterations 100 --no-gui
echo "CUDA cơ sở"
./linux/build/kmeans_cuda "1410756.jpg" --k 8 --iterations 100 --block-size 256 --no-gui
echo "CUDA tối ưu theo block"
./linux/build/kmeans_cuda_block "1410756.jpg" --k 8 --iterations 100 --block-size 256 --no-gui
```

Cả hai bản CUDA in `version=CUDA`. Giữ dòng `echo` hoặc tên file thực thi trong ảnh chụp để phân biệt. Mã nguồn bản tối ưu nằm trong `linux/kmeans_cuda_block.cu` và được CMake biên dịch thành `kmeans_cuda_block` khi có CUDA Toolkit. Phụ lục A mô tả kernel đã dùng để đo trong báo cáo.

## Biểu đồ từ các bảng số liệu

Script [tao_bieu_do.py](tao_bieu_do.py) đọc trực tiếp các bảng trong file DOCX. Chạy từ thư mục gốc dự án:

```bash
uv run --with matplotlib hinh_bao_cao/tao_bieu_do.py
```

Nếu Python của bạn đã có Matplotlib, chạy `python hinh_bao_cao/tao_bieu_do.py`. Có thể truyền `--bao-cao duong-dan.docx` nếu đổi tên file Word. Giữ cấu trúc bảng khi cập nhật số liệu. Mỗi lần chạy sẽ xuất lại các file biểu đồ dưới đây.

| Vị trí | Ảnh xuất sẵn | Số liệu |
|---|---|---|
| **Hình 3.2** | [PNG](hinh_3_2_cuda_truoc_sau.png) · [SVG](hinh_3_2_cuda_truoc_sau.svg) | Bảng 3.1, trung vị thời gian CUDA cơ sở và CUDA theo block. |
| **Hình 4.3** | [PNG](hinh_4_3_thoi_gian_cpu_gpu.png) · [SVG](hinh_4_3_thoi_gian_cpu_gpu.svg) | Bảng 4.4, trung vị thời gian CPU và GPU của cả ba ảnh. |
| **Hình 4.4** | [PNG](hinh_4_4_speedup_openmp_mpi.png) · [SVG](hinh_4_4_speedup_openmp_mpi.svg) | Bảng 4.6, độ tăng tốc theo số luồng OpenMP và số tiến trình MPI. Hai ô có thang dọc riêng. |

Sau khi chèn hình vào Word, bấm **Ctrl+A rồi F9** để cập nhật số trang trong mục lục và danh mục hình.
