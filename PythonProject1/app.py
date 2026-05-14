import streamlit as st
import cv2
import numpy as np
from PIL import Image
from datetime import datetime
from pipeline import nhan_dien_bien_so
from database import (
    xe_ra, tra_cuu_bien_so,
    lay_xe_trong_bai, lay_lich_su,
    tong_doanh_thu_hom_nay
)

# =============================================
# CẤU HÌNH TRANG
# =============================================
st.set_page_config(
    page_title="Bãi Giữ Xe Thông Minh",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Hệ thống quản lý bãi giữ xe thông minh")
st.caption("YOLOv8 + EasyOCR + SQL Server")

# =============================================
# 3 TAB CHÍNH
# =============================================
tab1, tab2, tab3 = st.tabs([
    "📷 Nhận diện biển số",
    "🅿️ Xe đang trong bãi",
    "📋 Lịch sử & Doanh thu"
])

# =============================================
# TAB 1: NHẬN DIỆN
# =============================================
with tab1:
    st.subheader("Nhận diện biển số xe")

    col1, col2 = st.columns([1, 1])

    with col1:
        upload = st.file_uploader(
            "Upload ảnh xe",
            type=["jpg", "jpeg", "png"]
        )

        loai_xe_map = {"Xe máy": 1, "Ô tô": 2, "Xe tải": 3}
        loai_xe_chon = st.selectbox("Loại xe (nếu không tự nhận diện được)",
                                     list(loai_xe_map.keys()))

        col_vao, col_ra = st.columns(2)
        btn_vao = col_vao.button("🚗 Xe VÀO", use_container_width=True, type="primary")
        btn_ra  = col_ra.button("🚪 Xe RA",  use_container_width=True)

    with col2:
        if upload:
            # Lưu ảnh tạm
            img_path = f"temp_{upload.name}"
            with open(img_path, "wb") as f:
                f.write(upload.getbuffer())

            st.image(upload, caption="Ảnh đầu vào", use_column_width=True)

            if btn_vao or btn_ra:
                with st.spinner("Đang nhận diện..."):
                    ket_qua = nhan_dien_bien_so(img_path, ghi_db=False)

                if not ket_qua:
                    st.error("Không nhận diện được biển số!")
                else:
                    for item in ket_qua:
                        bien_so = item['bien_so_final']
                        hop_le  = item['hop_le']

                        if hop_le:
                            st.success(f"✅ Biển số: **{bien_so}**")
                            st.metric("YOLO", f"{item['yolo_conf']:.1%}")
                            st.metric("OCR",  f"{item['ocr_conf']:.1%}")

                            if btn_vao:
                                loai_xe = loai_xe_map[loai_xe_chon]
                                ok, msg = __import__('database').xe_vao(bien_so, loai_xe)
                                if ok:
                                    st.success(f"✅ {msg}")
                                else:
                                    st.warning(f"⚠️ {msg}")

                            elif btn_ra:
                                ok, msg, phi = xe_ra(bien_so)
                                if ok:
                                    st.success(f"✅ {msg}")
                                    st.balloons()
                                else:
                                    st.error(f"❌ {msg}")
                        else:
                            st.error(f"❌ Biển số không hợp lệ: {item['bien_so_raw']}")

                # Hiển thị ảnh kết quả
                result_img = cv2.imread("pipeline_result.jpg")
                if result_img is not None:
                    result_img = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)
                    st.image(result_img, caption="Kết quả nhận diện", use_column_width=True)

    # Nhập biển số thủ công
    st.divider()
    st.subheader("Nhập biển số thủ công")
    col3, col4, col5 = st.columns([2, 1, 1])
    bien_so_thu_cong = col3.text_input("Biển số", placeholder="VD: 51A-12345")
    loai_xe_tc = col4.selectbox("Loại xe", list(loai_xe_map.keys()), key="tc")
    col5.write("")
    col5.write("")

    col_vao2, col_ra2 = col5.columns(2)
    if st.button("🚗 Vào", key="vao_tc") and bien_so_thu_cong:
        ok, msg = __import__('database').xe_vao(
            bien_so_thu_cong.upper(), loai_xe_map[loai_xe_tc])
        st.success(msg) if ok else st.warning(msg)

    if st.button("🚪 Ra", key="ra_tc") and bien_so_thu_cong:
        ok, msg, phi = xe_ra(bien_so_thu_cong.upper())
        st.success(msg) if ok else st.error(msg)

# =============================================
# TAB 2: XE TRONG BÃI
# =============================================
with tab2:
    st.subheader("Xe đang trong bãi")

    if st.button("🔄 Làm mới", key="refresh_tab2"):
        st.rerun()

    xe_list = lay_xe_trong_bai()

    if not xe_list:
        st.info("Bãi xe hiện đang trống.")
    else:
        st.metric("Tổng số xe", len(xe_list))
        st.dataframe(
            data=[{
                "Biển số"     : x["bien_so"],
                "Loại xe"     : x["ten_loai"],
                "Chủ xe"      : x["ten_chu"] or "Không rõ",
                "Giờ vào"     : x["thoi_gian_vao"].strftime("%H:%M %d/%m"),
                "Số giờ"      : f"{x['so_gio']}h",
                "Phí tạm tính": f"{x['phi_tam_tinh']}k",
            } for x in xe_list],
            use_container_width=True,
            hide_index=True
        )

        # Cho phép thu phí trực tiếp từ tab 2
        st.divider()
        st.subheader("Thu phí xe ra")
        bien_so_ra = st.selectbox(
            "Chọn biển số",
            [x["bien_so"] for x in xe_list]
        )
        if st.button("🚪 Cho xe ra & thu phí", type="primary"):
            ok, msg, phi = xe_ra(bien_so_ra)
            if ok:
                st.success(f"✅ {msg}")
                st.balloons()
                st.rerun()
            else:
                st.error(f"❌ {msg}")

# =============================================
# TAB 3: LỊCH SỬ & DOANH THU
# =============================================
with tab3:
    st.subheader("Lịch sử vào/ra & Doanh thu")

    if st.button("🔄 Làm mới", key="refresh_tab3"):
        st.rerun()

    # Doanh thu hôm nay
    doanh_thu = tong_doanh_thu_hom_nay()
    col_dt1, col_dt2, col_dt3 = st.columns(3)
    col_dt1.metric("💰 Doanh thu hôm nay", f"{doanh_thu}k")

    lich_su = lay_lich_su(limit=50)
    da_ra   = [x for x in lich_su if x["trang_thai"] == "da_ra"]
    col_dt2.metric("🚗 Lượt xe hôm nay", len(da_ra))
    col_dt3.metric("🅿️ Xe trong bãi",
                   len([x for x in lich_su if x["trang_thai"] == "trong_bai"]))

    st.divider()

    if not lich_su:
        st.info("Chưa có dữ liệu lịch sử.")
    else:
        st.dataframe(
            data=[{
                "Biển số"  : x["bien_so"],
                "Loại xe"  : x["ten_loai"] or "—",
                "Chủ xe"   : x["ten_chu"]  or "Không rõ",
                "Giờ vào"  : x["thoi_gian_vao"].strftime("%H:%M %d/%m") if x["thoi_gian_vao"] else "—",
                "Giờ ra"   : x["thoi_gian_ra"].strftime("%H:%M %d/%m")  if x["thoi_gian_ra"]  else "Đang trong bãi",
                "Phí (k)"  : x["phi_thu"] or 0,
                "Trạng thái": "✅ Đã ra" if x["trang_thai"] == "da_ra" else "🅿️ Trong bãi",
            } for x in lich_su],
            use_container_width=True,
            hide_index=True
        )