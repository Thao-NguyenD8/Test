import streamlit as st
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

# --- BỘ NÃO AI (Copy nguyên xi từ bài thực hành của bạn) ---
du_lieu = {'So_Gio_Hoc': [10, 2, 15, 4], 'So_Buoi_Den_Lop': [5, 1, 6, 2], 'Ket_Qua': [1, 0, 1, 0]}
df = pd.DataFrame(du_lieu)
X = df[['So_Gio_Hoc', 'So_Buoi_Den_Lop']]
y = df['Ket_Qua']

model = DecisionTreeClassifier(random_state=42)
model.fit(X, y)

# --- GIAO DIỆN WEB (Dùng công cụ Streamlit 'st') ---
st.title("🔮 Phần Mềm Dự Đoán Đậu / Rớt Môn Học")
st.write("Nhập thông số của bạn vào bên dưới để AI dự đoán kết quả nhé!")

# Tạo 2 ô nhập số cho người dùng gõ vào trên web
gio_hoc = st.number_input("Nhập số giờ học của bạn:", min_value=0, max_value=100, value=10)
buoi_hoc = st.number_input("Nhập số buổi đến lớp:", min_value=0, max_value=100, value=5)

# Tạo một nút bấm mang tên "Dự đoán kết quả"
if st.button("Bấm vào đây để AI dự đoán"):
    # Đóng gói dữ liệu người dùng vừa gõ trên web thành bảng dữ liệu để đưa vào AI
    nguoi_dung_moi = pd.DataFrame([{'So_Gio_Hoc': gio_hoc, 'So_Buoi_Den_Lop': buoi_hoc}])
    
    # AI tính toán dự đoán
    ket_qua = model.predict(nguoi_dung_moi)[0]
    
    # Hiển thị kết quả đẹp mắt ra màn hình web
    st.subheader("🤖 Kết quả từ AI:")
    if ket_qua == 1:
        st.success("🎉 Chúc mừng! AI dự đoán bạn sẽ ĐẬU môn này!")
    else:
        st.error("😭 Tiếc quá! AI dự đoán bạn có nguy cơ RỚT, hãy cố gắng lên nhé!")
