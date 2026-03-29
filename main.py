import streamlit as st
from backend import qa_agent, clear_session_history, get_session_history, history_dir
import os

# 添加自定义CSS样式，使按钮与文本框底端对齐
st.markdown("""
<style>
.stButton > button {
    margin-top: 26px;
}
</style>
""", unsafe_allow_html=True)

st.title("📑 AI智能PDF问答工具")

# 初始化会话状态
if 'session_id' not in st.session_state:
    st.session_state.session_id = ""
if 'session_names' not in st.session_state:
    st.session_state.session_names = {}
if 'current_user' not in st.session_state:
    st.session_state.current_user = ""
if 'input_key' not in st.session_state:
    st.session_state.input_key = 0

# 侧边栏
with st.sidebar:
    openai_api_key = st.text_input("请输入DeepSeek API密钥：", type="password")
    selected_model = st.selectbox(
    "请选择模型：",           # 显示给用户的标签
    ("deepseek-chat", "deepseek-reasoner")      # 选项列表（也可以是列表）
)
    st.markdown("[获取DeepSeek API key](https://platform.deepseek.com)")
    user_id = st.text_input("用户名：", value=st.session_state.current_user, key="user_id_input")
    # 验证用户名：禁止包含 / \ _ 符号
    forbidden_chars = ['/', '\\', '_']
    has_forbidden = any(char in user_id for char in forbidden_chars)
    if has_forbidden:
        st.error("用户名不能包含以下符号：/、\\、_")
    elif user_id and user_id != st.session_state.current_user:
        st.session_state.current_user = user_id
        # 切换用户时，检查该用户是否有会话
        user_session_count = 0
        if os.path.exists(history_dir):
            for filename in os.listdir(history_dir):
                if filename.endswith('.json') and filename.startswith(user_id + "_"):
                    user_session_count += 1
        # 创建新会话
        st.session_state.session_id = f"{user_id}_1"
        st.rerun()
    st.divider()  #分隔线

    # 显示所有历史会话
    st.subheader("历史会话列表")
    # 从文件目录读取历史会话列表
    user_sessions = {}
    if os.path.exists(history_dir):
        for filename in os.listdir(history_dir):
            if filename.endswith('.json'):
                session_key = filename[:-5]
                user_id_from_file = session_key.split("_")[0] if "_" in session_key else session_key
                if user_id_from_file not in user_sessions:
                    user_sessions[user_id_from_file] = []
                user_sessions[user_id_from_file].append(session_key)
    # 用折叠展开组件储存会话消息
    for user_id_key, sessions in user_sessions.items():
        # 当前用户的折叠组件默认展开
        is_expanded = (user_id_key == st.session_state.current_user)
        with st.expander(f"用户: {user_id_key}", expanded=is_expanded):
            for session_key in sessions:
                session_name = st.session_state.session_names.get(session_key,
                                                                  f"消息{session_key.split('_')[-1]}")
                # 高亮显示当前选中的会话
                is_current = (session_key == st.session_state.session_id)
                button_label = f"▶ {session_name}" if is_current else f"{session_name}"
                if st.button(button_label, key=f"switch_{session_key}", use_container_width=True):
                    st.session_state.session_id = session_key
                    st.rerun()




# 主对话框
upload_file = st.file_uploader("上传你的PDF文件：", type="pdf",
                               key=f"upload_{st.session_state.input_key}")
# 使用 container 将输入框和发送按钮放在同一行并水平对齐
with st.container():
    # 使用 columns 将输入框和按钮放在同一行
    col1, col2 = st.columns([5, 1])
    with col1:
    #“disabled=not upload_file or not openai_api_key”当用户没有上传文件或没有提供密钥，输入框无法输入内容
        question = st.text_input("输入你的问题:", key=f"question_{st.session_state.input_key}",
                             disabled=not upload_file or not openai_api_key)
    with col2:
    # 添加发送按钮
        send_button = st.button("发送",
                                disabled=not upload_file
                                         or not openai_api_key
                                         or not question
                                         or has_forbidden)
if send_button:
    # 【修改】从文件目录统计用户会话数量
    user_id = st.session_state.current_user
    user_session_count = 0
    if os.path.exists(history_dir):
        for filename in os.listdir(history_dir):
            if filename.endswith('.json') and filename.startswith(user_id + "_"):
                user_session_count += 1
    # 检查当前 session_id 是否存在于文件中
    existing_sessions = []
    if os.path.exists(history_dir):
        existing_sessions = [f[:-5] for f in os.listdir(history_dir) if f.endswith('.json')]

    if st.session_state.session_id not in existing_sessions:
        new_session_id = f"{user_id}_{user_session_count + 1}"
        st.session_state.session_id = new_session_id
        st.session_state.session_names[st.session_state.session_id] = f"消息{user_session_count + 1}"

    # 显示用户消息
    with st.chat_message("user"):
        st.markdown(question)

    # 显示加载状态
    with st.chat_message("assistant"):
        with st.spinner("思考中..."):
            try:
                response = qa_agent(
                    openai_api_key = openai_api_key,
                    user_id = st.session_state.session_id,
                    upload_file = upload_file,
                    question = question,
                    model_name = selected_model
                )
                # 显示回答
                st.markdown(response)
            except Exception as e:
                st.error(f"❌ 错误: {str(e)}")

# 【修改】从文件检查历史是否存在，使用 get_session_history 读取历史
history_file_path = os.path.join(history_dir, f"{st.session_state.session_id}.json")
if os.path.exists(history_file_path):
    with st.expander("历史消息", expanded=False):
        new_name = st.text_input(
            "会话名称",
            value=st.session_state.session_names.get(st.session_state.session_id,
                                                     f"消息{st.session_state.session_id.split('_')[-1]}"),
            key=f"session_name_{st.session_state.session_id}"
        )
        if new_name != st.session_state.session_names.get(st.session_state.session_id):
            st.session_state.session_names[st.session_state.session_id] = new_name
            st.rerun()

        # 【修改】使用后端的 get_session_history 读取历史消息
        session_history = get_session_history(st.session_state.session_id)
        for i, msg in enumerate(session_history.messages):
            if msg.type == "human":
                with st.chat_message("user"):
                    st.write(msg.content)
            elif msg.type == "ai":
                with st.chat_message("assistant"):
                    st.write(msg.content)
else:
    st.info("暂无对话历史，请开始提问")

# 清除对话按钮
# 【修改】简化清除逻辑，直接调用后端函数
if st.sidebar.button("清除当前对话", use_container_width=True):
    clear_session_history(st.session_state.session_id)
    if st.session_state.session_id in st.session_state.session_names:
        del st.session_state.session_names[st.session_state.session_id]
    st.session_state.input_key += 1
    st.rerun()

# 创建新会话按钮
# 【修改】从文件目录统计用户会话数量
if st.button("创建新会话", use_container_width=True):
    user_id = st.session_state.current_user
    user_session_count = 0
    if os.path.exists(history_dir):
        for filename in os.listdir(history_dir):
            if filename.endswith('.json') and filename.startswith(user_id + "_"):
                user_session_count += 1
    new_session_id = f"{user_id}_{user_session_count + 1}"
    st.session_state.session_id = new_session_id
    st.session_state.input_key += 1
    st.rerun()
