"""从论文 PDF 中提取 Fig. 5/6/7 所在页面的截图。"""
import fitz

doc = fitz.open(r"A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_Industrial_Internet_of_Things_Systems.pdf")

# 查找包含 Fig. 5/6/7 的页面
target_figs = ["Fig. 5", "Fig. 6", "Fig. 7"]
for i in range(doc.page_count):
    page = doc[i]
    text = page.get_text()
    found = [fig for fig in target_figs if fig in text]
    if found:
        print(f"Page {i+1} contains: {found}")
        # 高分辨率渲染整页
        mat = fitz.Matrix(3.0, 3.0)  # 3x zoom
        pix = page.get_pixmap(matrix=mat)
        out_path = f"artifacts/legacy_5g/figures/paper_page_{i+1}_fig567.png"
        pix.save(out_path)
        print(f"  Saved to {out_path}")

doc.close()
print("Done")
