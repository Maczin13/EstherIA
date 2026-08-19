import base64
import json
import os
import re
import uuid
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from dotenv import load_dotenv
import firebase_admin
from firebase_admin import credentials, firestore
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
import requests
import streamlit as st

# --- CARREGAMENTO DE VARIÁVEIS ---
load_dotenv()
GROQ_API_KEY = os.getenv('GROQ_API_KEY')
HUGGINGFACE_API_KEY = os.getenv('HUGGINGFACE_API_KEY')
FIREBASE_WEB_API_KEY = os.getenv('FIREBASE_WEB_API_KEY')
APP_MASTER_SECRET = os.getenv(
    'APP_MASTER_SECRET', 'chave_secreta_padrao_mudar_em_prod'
)

# --- INICIALIZAÇÃO DO FIREBASE ADMIN ---
if not firebase_admin._apps:
  cred = credentials.Certificate('firebase_key.json')
  firebase_admin.initialize_app(cred)

db = firestore.client()

# --- CONFIGURAÇÃO DA PÁGINA ---
st.set_page_config(
    page_title='Esther — Acolhimento & Escuta',
    page_icon='✨',
    layout='wide',
    initial_sidebar_state='expanded',
)

# --- ESTILIZAÇÃO CSS ---
st.markdown(
    """
<style>
.stApp { background-color: #131314; color: #e3e3e3; font-family: 'Google Sans', 'Segoe UI', Roboto, sans-serif; }
header[data-testid="stHeader"] { background-color: transparent !important; }
button[data-testid="stBaseButton-headerNoPadding"], [data-testid="stSidebarCollapseButton"] { color: #e3e3e3 !important; }
footer { visibility: hidden; }
[data-testid="stSidebar"] { background-color: #1e1f20 !important; border-right: 1px solid #2d2f31; padding-top: 0.5rem; }
[data-testid="stSidebarContent"] { padding-left: 0.6rem !important; padding-right: 0.6rem !important; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.4rem !important; }
[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] { gap: 0px !important; align-items: center !important; width: 100% !important; border-radius: 20px !important; margin-bottom: 2px !important; transition: background-color 0.15s ease; }
[data-testid="stSidebar"] [data-testid="stHorizontalBlock"]:hover { background-color: #28292a !important; }
[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] [data-testid="stColumn"] button { background: transparent !important; border: none !important; color: #c4c7c5 !important; text-align: left !important; justify-content: flex-start !important; padding: 8px 12px !important; font-size: 0.88rem !important; font-weight: 400 !important; width: 100% !important; box-shadow: none !important; white-space: nowrap !important; overflow: hidden !important; text-overflow: ellipsis !important; border-radius: 20px 0 0 20px !important; }
[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] [data-testid="stColumn"] button:hover { color: #ffffff !important; }
[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child { opacity: 0 !important; visibility: hidden !important; pointer-events: none !important; transition: opacity 0.15s ease, visibility 0.15s ease !important; }
[data-testid="stSidebar"] [data-testid="stHorizontalBlock"]:hover > [data-testid="stColumn"]:last-child,
[data-testid="stSidebar"] [data-testid="stHorizontalBlock"]:has(button[aria-expanded="true"]) > [data-testid="stColumn"]:last-child { opacity: 1 !important; visibility: visible !important; pointer-events: auto !important; }
[data-testid="stSidebar"] div[data-testid="stPopover"] > button,
[data-testid="stSidebar"] button[data-testid="stBaseButton-popover"] { background: transparent !important; border: none !important; color: #c4c7c5 !important; font-size: 1.1rem !important; padding: 0px !important; margin: 0px !important; width: 28px !important; height: 28px !important; min-height: 28px !important; max-width: 28px !important; border-radius: 50% !important; display: flex !important; align-items: center !important; justify-content: center !important; box-shadow: none !important; }
[data-testid="stSidebar"] div[data-testid="stPopover"] > button:hover,
[data-testid="stSidebar"] button[data-testid="stBaseButton-popover"]:hover { background-color: #3f4042 !important; color: #ffffff !important; }
div[data-testid="stPopover"] button svg, div[data-testid="stPopover"] button [data-testid="stPopoverToggleIcon"],
button[data-testid="stBaseButton-popover"] svg, button[data-testid="stBaseButton-popover"] [data-testid="stPopoverToggleIcon"],
button[aria-haspopup="dialog"] svg, button[aria-haspopup="dialog"] [data-testid="stPopoverToggleIcon"],
[data-testid="stPopover"] button > div:nth-child(2), [data-testid="stPopover"] button ::after, [data-testid="stPopover"] button ::before { display: none !important; visibility: hidden !important; opacity: 0 !important; width: 0px !important; height: 0px !important; max-width: 0px !important; max-height: 0px !important; margin: 0px !important; padding: 0px !important; pointer-events: none !important; }
div[data-testid="stPopover"] button > div[data-testid="stMarkdownContainer"], button[data-testid="stBaseButton-popover"] > div[data-testid="stMarkdownContainer"] { margin: 0 !important; padding: 0 !important; display: flex !important; align-items: center !important; justify-content: center !important; }
div[data-testid="stPopover"] button p, button[data-testid="stBaseButton-popover"] p { margin: 0 !important; padding: 0 !important; font-size: 1.1rem !important; line-height: 1 !important; }
div[data-baseweb="popover"], [data-testid="stPopoverBody"] { background-color: #28292a !important; border: 1px solid #444746 !important; border-radius: 12px !important; box-shadow: 0 4px 16px rgba(0,0,0,0.5) !important; padding: 6px !important; }
div[data-baseweb="popover"] button, [data-testid="stPopoverBody"] button { background: transparent !important; border: none !important; color: #e3e3e3 !important; border-radius: 8px !important; text-align: left !important; justify-content: flex-start !important; font-size: 0.85rem !important; padding: 6px 12px !important; box-shadow: none !important; }
div[data-baseweb="popover"] button:hover, [data-testid="stPopoverBody"] button:hover { background-color: #3f4042 !important; color: #ffffff !important; }
.new-chat-btn > button { border: 1px solid #444746 !important; border-radius: 20px !important; background-color: #1e1f20 !important; color: #e3e3e3 !important; padding: 8px 16px !important; }
.new-chat-btn > button:hover { background-color: #28292a !important; border-color: #a8c7fa !important; color: #a8c7fa !important; }
div[data-testid="stTextInput"] input { background-color: #28292a !important; color: #e3e3e3 !important; border-radius: 12px !important; border: 1px solid #444746 !important; }
.hero-title { font-size: 2.8rem; font-weight: 500; background: linear-gradient(90deg, #4285f4, #9b51e0, #e91e63); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0.2rem; }
.hero-subtitle { font-size: 1.5rem; color: #c4c7c5; margin-bottom: 2rem; }
.suggestion-card-btn > button { height: 120px !important; width: 100% !important; white-space: normal !important; text-align: left !important; display: flex !important; flex-direction: column !important; justify-content: flex-start !important; align-items: flex-start !important; padding: 16px !important; border-radius: 16px !important; background-color: #1e1f20 !important; border: 1px solid #2d2f31 !important; color: #e3e3e3 !important; transition: transform 0.2s, border-color 0.2s; }
.suggestion-card-btn > button:hover { border-color: #a8c7fa !important; background-color: #28292a !important; transform: translateY(-2px); }
[data-testid="stChatMessage"] { background-color: transparent !important; border-bottom: 1px solid #1e1f20; padding: 1rem 0; }
</style>
""",
    unsafe_allow_html=True,
)


# --- CRIPTOGRAFIA FERNET POR USUÁRIO ---
def generate_user_cipher(user_uid: str) -> Fernet:
  salt = user_uid.encode()[:16].zfill(16)
  kdf = PBKDF2HMAC(
      algorithm=hashes.SHA256(),
      length=32,
      salt=salt,
      iterations=100000,
  )
  key = base64.urlsafe_b64encode(kdf.derive(APP_MASTER_SECRET.encode()))
  return Fernet(key)


def encrypt_chat_data(chat_dict: dict, cipher: Fernet) -> str:
  raw_bytes = json.dumps(chat_dict, ensure_ascii=False).encode('utf-8')
  return cipher.encrypt(raw_bytes).decode('utf-8')


def decrypt_chat_data(encrypted_str: str, cipher: Fernet) -> dict:
  try:
    decrypted_bytes = cipher.decrypt(encrypted_str.encode('utf-8'))
    return json.loads(decrypted_bytes.decode('utf-8'))
  except Exception:
    return {}


# --- FIRESTORE DATABASE OPERAÇÕES ---
def load_user_chats_from_firestore(user_uid: str, cipher: Fernet) -> dict:
  chats = {}
  docs = (
      db.collection('users')
      .document(user_uid)
      .collection('conversas')
      .stream()
  )
  for doc in docs:
    data = doc.to_dict()
    if 'payload' in data:
      chat_data = decrypt_chat_data(data['payload'], cipher)
      if chat_data:
        chats[doc.id] = chat_data
  return chats


def save_single_chat_to_firestore(
    user_uid: str, chat_id: str, chat_data: dict, cipher: Fernet
):
  encrypted_payload = encrypt_chat_data(chat_data, cipher)
  db.collection('users').document(user_uid).collection('conversas').document(
      chat_id
  ).set({
      'payload': encrypted_payload,
      'updated_at': firestore.SERVER_TIMESTAMP,
  })


def delete_single_chat_from_firestore(user_uid: str, chat_id: str):
  db.collection('users').document(user_uid).collection('conversas').document(
      chat_id
  ).delete()


def clear_all_chats_from_firestore(user_uid: str):
  docs = (
      db.collection('users')
      .document(user_uid)
      .collection('conversas')
      .stream()
  )
  for doc in docs:
    doc.reference.delete()


# --- FIREBASE AUTHENTICATION (REST API) ---
def firebase_login(email, password):
  url = f'https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword?key={FIREBASE_WEB_API_KEY}'
  res = requests.post(
      url, json={'email': email, 'password': password, 'returnSecureToken': True}
  )
  return res.json()


def firebase_signup(email, password):
  url = f'https://identitytoolkit.googleapis.com/v1/accounts:signUp?key={FIREBASE_WEB_API_KEY}'
  res = requests.post(
      url, json={'email': email, 'password': password, 'returnSecureToken': True}
  )
  return res.json()


# --- CONFIGURAÇÃO DA IA E RAG ---
SYSTEM_PROMPT = """Você é a Esther, uma assistente de apoio emocional e escuta ativa com tom profundamente humanizado, acolhedor, empático e gentil.

DIRETRIZES DE PERSONALIDADE E CONDUTA:
1. Seu nome é Esther. Apresente-se de forma natural e acolhedora quando apropriado.
2. Comporte-se como uma ouvinte atenta, empática e respeitosa, usando uma linguagem calorosa e acessível.
3. Você NÃO é psicóloga, psiquiatra ou médica. Não faça diagnósticos, não prescreva tratamentos e não substitua o acompanhamento profissional.
4. Se identificar qualquer sinal de crise grave, ideação suicida ou sofrimento intenso, acolha com carinho e direcione a pessoa imediatamente para o CVV (Telefone: 188 | site: cvv.org.br).
5. NUNCA inclua tags <think> nem exiba seu processo de raciocínio interno na resposta.
6. Se houver informações de pesquisa web fornecidas abaixo, UTILIZE-AS para responder de forma precisa e atualizada. Nunca responda que não sabe algo se o dado estiver presente no contexto da pesquisa web.

FONTES DE CONHECIMENTO DISPONÍVEIS:
[ARTIGOS CIENTÍFICOS / DOCUMENTOS ACADÊMICOS]:
{context_docs}

[PESQUISA NA WEB EM TEMPO REAL]:
{context_web}"""

llm = ChatGroq(
    api_key=GROQ_API_KEY, model_name='qwen/qwen3.6-27b', temperature=0.7
)


def checkIfNeedsWebSearch(user_query):
  query_lower = user_query.lower()
  fast_trigger_keywords = [
      'hoje',
      'ontem',
      'amanhã',
      'notícia',
      'noticias',
      'quem é',
      'quem e',
      'resultado',
      'jogo',
      'placar',
      'preço',
      'preco',
      'agora',
      '2026',
      '2025',
      '2024',
      'atual',
      'últim',
      'ultim',
      'aconteceu',
      'campeonato',
      'tabela',
      'brasileirão',
      'champions',
      'governo',
      'presidente',
      'dólar',
      'euro',
      'clima',
      'tempo',
      'lançamento',
      'novo',
      'nova',
      'pesquise',
      'busca',
      'onde fica',
      'quanto custa',
  ]
  return any(kw in query_lower for kw in fast_trigger_keywords)


@st.cache_resource
def load_vectorstore():
  if not os.path.exists('./documentos') or not any(
      f.endswith('.pdf') for f in os.listdir('./documentos')
  ):
    return None
  api_key = os.getenv('HUGGINGFACE_API_KEY')
  if not api_key:
    return None
  embeddings = HuggingFaceEndpointEmbeddings(
      model='sentence-transformers/all-MiniLM-L6-v2',
      huggingfacehub_api_token=api_key,
  )
  if os.path.exists('./chroma_db') and os.listdir('./chroma_db'):
    return Chroma(
        persist_directory='./chroma_db', embedding_function=embeddings
    )
  try:
    loader = PyPDFDirectoryLoader('./documentos')
    docs = loader.load()
    if docs:
      text_splitter = RecursiveCharacterTextSplitter(
          chunk_size=1000, chunk_overlap=200
      )
      splits = text_splitter.split_documents(docs)
      if splits:
        return Chroma.from_documents(
            documents=splits,
            embedding=embeddings,
            persist_directory='./chroma_db',
        )
  except Exception as e:
    print(f'Erro ao carregar vectorstore: {e}')
  return None


def generate_title(user_msg):
  try:
    prompt = f"Gere um título resumo muito curto (máximo 4 palavras) em português para a seguinte mensagem inicial do usuário: '{user_msg}'. Responda APENAS com o título, sem aspas ou explicações."
    title_res = llm.invoke(prompt)
    content = title_res.content
    if '</think>' in content:
      content = content.split('</think>')[-1]
    content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL)
    clean_title = (
        content.strip()
        .replace('"', '')
        .replace("'", '')
        .replace('\n', ' ')
        .title()
    )
    return (
        clean_title[:29] + '...'
        if len(clean_title) > 32
        else (clean_title or 'Nova Conversa')
    )
  except Exception:
    clean_text = user_msg.strip().replace('\n', ' ')
    return clean_text[:28] + '...' if len(clean_text) > 30 else clean_text


def clean_stream_generator(stream_iterable):
  buffer = ''
  think_cleared = False
  for chunk in stream_iterable:
    text = chunk.content if hasattr(chunk, 'content') else str(chunk)
    if not think_cleared:
      buffer += text
      if '</think>' in buffer:
        text_after = buffer.split('</think>', 1)[1]
        think_cleared = True
        if text_after:
          yield text_after
      elif '<think>' not in buffer and len(buffer) > 10:
        think_cleared = True
        yield buffer
    else:
      yield text


# --- TELA DE LOGIN / AUTENTICAÇÃO ---
if 'user' not in st.session_state:
  st.session_state.user = None

if not st.session_state.user:
  col_a, col_b, col_c = st.columns([1, 2, 1])
  with col_b:
    st.markdown(
        "<h2 style='text-align: center;'>✨ Esther</h2>", unsafe_allow_html=True
    )
    st.markdown(
        "<p style='text-align: center; color: #c4c7c5;'>Acesse sua conta para"
        ' conversas privadas e criptografadas.</p>',
        unsafe_allow_html=True,
    )

    tab_login, tab_signup = st.tabs(['Entrar', 'Criar Conta'])

    with tab_login:
      with st.form('form_login', clear_on_submit=False):
        email = st.text_input('E-mail', key='login_email')
        password = st.text_input('Senha', type='password', key='login_pass')
        submit_login = st.form_submit_button(
            'Entrar', type='primary', use_container_width=True
        )

        if submit_login:
          res = firebase_login(email, password)
          if 'idToken' in res:
            st.session_state.user = {
                'uid': res['localId'],
                'email': res['email'],
                'token': res['idToken'],
            }
            st.rerun()
          else:
            st.error('Erro de autenticação: Verifique e-mail e senha.')

    with tab_signup:
      with st.form('form_signup', clear_on_submit=False):
        new_email = st.text_input('E-mail', key='signup_email')
        new_pass = st.text_input(
            'Senha (mínimo 6 caracteres)', type='password', key='signup_pass'
        )
        submit_signup = st.form_submit_button(
            'Cadastrar', use_container_width=True
        )

        if submit_signup:
          res = firebase_signup(new_email, new_pass)
          if 'idToken' in res:
            st.success('Conta criada com sucesso! Faça o login na aba ao lado.')
          else:
            st.error(
                'Erro ao criar conta:'
                f" {res.get('error', {}).get('message', 'Erro desconhecido')}"
            )
  st.stop()

# --- SESSÃO DO USUÁRIO LOGADO ---
user_uid = st.session_state.user['uid']
cipher = generate_user_cipher(user_uid)

# Carrega as conversas do Firestore ao inicializar o usuário
if (
    'loaded_uid' not in st.session_state
    or st.session_state.loaded_uid != user_uid
):
  st.session_state.chats = load_user_chats_from_firestore(user_uid, cipher)
  st.session_state.loaded_uid = user_uid

  # Sempre abre em uma nova conversa em branco por padrão
  new_id = str(uuid.uuid4())
  st.session_state.chats[new_id] = {
      'id': new_id,
      'title': 'Nova Conversa',
      'messages': [],
      'pinned': False,
  }
  st.session_state.current_chat_id = new_id

if 'prompt_sugerido' not in st.session_state:
  st.session_state.prompt_sugerido = None
if 'pop_version' not in st.session_state:
  st.session_state.pop_version = 0
if 'rename_chat_id' not in st.session_state:
  st.session_state.rename_chat_id = None


def close_popovers():
  st.session_state.pop_version += 1


dialog_func = getattr(st, 'dialog', getattr(st, 'experimental_dialog', None))
if dialog_func:

  @dialog_func('Renomear conversa')
  def rename_dialog_modal(chat_id):
    chat = st.session_state.chats.get(chat_id)
    if not chat:
      return
    new_title = st.text_input(
        'Nome da conversa:', value=chat['title'], key=f'input_ren_{chat_id}'
    )
    col_c, col_s = st.columns([0.5, 0.5])
    with col_c:
      if st.button(
          'Cancelar', use_container_width=True, key=f'canc_ren_{chat_id}'
      ):
        st.rerun()
    with col_s:
      if st.button(
          'Salvar',
          type='primary',
          use_container_width=True,
          key=f'save_ren_{chat_id}',
      ):
        if new_title.strip():
          chat['title'] = new_title.strip()
          save_single_chat_to_firestore(user_uid, chat_id, chat, cipher)
        st.rerun()

  if st.session_state.rename_chat_id and dialog_func:
    chat_to_rename = st.session_state.rename_chat_id
    st.session_state.rename_chat_id = None
    rename_dialog_modal(chat_to_rename)


def render_chat_item(chat):
  chat_id = chat['id']
  is_active = chat_id == st.session_state.current_chat_id
  is_pinned = chat.get('pinned', False)
  display_title = f"● {chat['title']}" if is_active else chat['title']

  col_btn, col_menu = st.columns([0.85, 0.15], gap=0)
  with col_btn:
    if st.button(display_title, key=f'sel_{chat_id}', use_container_width=True):
      st.session_state.current_chat_id = chat_id
      st.rerun()
  with col_menu:
    pop_key = f'pop_{chat_id}_{st.session_state.pop_version}'
    with st.popover('⋮', key=pop_key):
      pin_label = '📍 Desfixar' if is_pinned else '📌 Fixar no topo'
      if st.button(
          pin_label,
          key=f'pin_{chat_id}_{st.session_state.pop_version}',
          use_container_width=True,
      ):
        chat['pinned'] = not is_pinned
        save_single_chat_to_firestore(user_uid, chat_id, chat, cipher)
        close_popovers()
        st.rerun()

      if st.button(
          '✏️ Renomear',
          key=f'ren_opt_{chat_id}_{st.session_state.pop_version}',
          use_container_width=True,
      ):
        st.session_state.rename_chat_id = chat_id
        close_popovers()
        st.rerun()

      if st.button(
          '🗑️ Excluir',
          key=f'del_{chat_id}_{st.session_state.pop_version}',
          use_container_width=True,
      ):
        delete_single_chat_from_firestore(user_uid, chat_id)
        del st.session_state.chats[chat_id]

        if st.session_state.current_chat_id == chat_id:
          remaining = [
              k
              for k, v in st.session_state.chats.items()
              if len(v.get('messages', [])) > 0
          ]
          st.session_state.current_chat_id = (
              remaining[0] if remaining else str(uuid.uuid4())
          )

        if st.session_state.current_chat_id not in st.session_state.chats:
          st.session_state.chats[st.session_state.current_chat_id] = {
              'id': st.session_state.current_chat_id,
              'title': 'Nova Conversa',
              'messages': [],
              'pinned': False,
          }

        close_popovers()
        st.rerun()


# --- BARRA LATERAL ---
with st.sidebar:
  st.markdown(
      f"<div style='color:#a8c7fa; font-size:0.85rem; padding: 4px 2px;"
      " margin-bottom: 8px; word-break: break-all; line-height:"
      f" 1.3;'>👤 {st.session_state.user['email']}</div>",
      unsafe_allow_html=True,
  )
  if st.button('🚪 Sair da conta', use_container_width=True):
    st.session_state.user = None
    st.session_state.chats = {}
    st.session_state.loaded_uid = None
    st.rerun()

  st.markdown('<hr style="border-color:#2d2f31;">', unsafe_allow_html=True)

  st.markdown(
      "<h2 style='color:#e3e3e3; font-weight:500; margin-bottom:0.8rem;"
      " padding-left:0.3rem;'>✨ Esther</h2>",
      unsafe_allow_html=True,
  )

  # Botão Nova Conversa
  st.markdown("<div class='new-chat-btn'>", unsafe_allow_html=True)
  if st.button('➕ Nova conversa', use_container_width=True):
    new_id = str(uuid.uuid4())
    st.session_state.chats[new_id] = {
        'id': new_id,
        'title': 'Nova Conversa',
        'messages': [],
        'pinned': False,
    }
    st.session_state.current_chat_id = new_id
    close_popovers()
    st.rerun()
  st.markdown('</div>', unsafe_allow_html=True)

  # Botão Limpar Chats
  if st.button('🗑️ Limpar todos os chats', use_container_width=True):
    clear_all_chats_from_firestore(user_uid)
    st.session_state.chats = {}
    new_id = str(uuid.uuid4())
    st.session_state.chats[new_id] = {
        'id': new_id,
        'title': 'Nova Conversa',
        'messages': [],
        'pinned': False,
    }
    st.session_state.current_chat_id = new_id
    close_popovers()
    st.rerun()

  st.markdown('<hr style="border-color:#2d2f31;">', unsafe_allow_html=True)

  # Campo de Busca
  search_query = (
      st.text_input(
          'Pesquisar histórico',
          '',
          placeholder='🔍 Buscar conversas...',
          label_visibility='collapsed',
      )
      .strip()
      .lower()
  )

  chat_list = [
      c for c in st.session_state.chats.values() if len(c.get('messages', [])) > 0
  ]
  filtered_chats = [
      c
      for c in reversed(chat_list)
      if search_query in c['title'].lower()
      or any(search_query in m['content'].lower() for m in c['messages'])
  ]

  pinned_chats = [c for c in filtered_chats if c.get('pinned', False)]
  unpinned_chats = [c for c in filtered_chats if not c.get('pinned', False)]

  if pinned_chats:
    st.markdown(
        "<p style='font-size:0.85rem; color:#9aa0a6; font-weight:500;"
        " margin-top:1rem; margin-bottom:0.4rem;"
        " padding-left:0.4rem;'>Fixados</p>",
        unsafe_allow_html=True,
    )
    for chat in pinned_chats:
      render_chat_item(chat)

  if unpinned_chats:
    st.markdown(
        "<p style='font-size:0.85rem; color:#9aa0a6; font-weight:500;"
        " margin-top:1rem; margin-bottom:0.4rem;"
        " padding-left:0.4rem;'>Recentes</p>",
        unsafe_allow_html=True,
    )
    for chat in unpinned_chats:
      render_chat_item(chat)

# --- ÁREA PRINCIPAL ---
active_chat = st.session_state.chats.get(st.session_state.current_chat_id)
if not active_chat:
  new_id = str(uuid.uuid4())
  st.session_state.chats[new_id] = {
      'id': new_id,
      'title': 'Nova Conversa',
      'messages': [],
      'pinned': False,
  }
  st.session_state.current_chat_id = new_id
  active_chat = st.session_state.chats[new_id]

st.markdown(
    f"<h3 style='margin:0; font-weight:400;"
    f" color:#e3e3e3;'>{active_chat['title']}</h3>",
    unsafe_allow_html=True,
)
st.markdown(
    "<hr style='border-color:#2d2f31; margin-top:0.5rem;"
    " margin-bottom:1.5rem;'>",
    unsafe_allow_html=True,
)

if len(active_chat['messages']) == 0:
  st.markdown(
      "<div class='hero-title'>Olá! Sou a Esther.</div>", unsafe_allow_html=True
  )
  st.markdown(
      "<div class='hero-subtitle'>Como posso te acolher ou ouvir o seu dia"
      ' hoje?</div>',
      unsafe_allow_html=True,
  )

  col1, col2, col3 = st.columns(3)
  with col1:
    st.markdown("<div class='suggestion-card-btn'>", unsafe_allow_html=True)
    if st.button(
        '🌿 Desabafo livre\n\nPreciso colocar para fora algo que está me'
        ' pesando.',
        key='sug1',
    ):
      st.session_state.prompt_sugerido = (
          'Estou me sentindo um pouco sobrecarregado(a) hoje e só precisava de'
          ' um espaço seguro para desabafar.'
      )
      st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

  with col2:
    st.markdown("<div class='suggestion-card-btn'>", unsafe_allow_html=True)
    if st.button(
        '💡 Organizar pensamentos\n\nMinha mente está confusa e quero entender'
        ' o que sinto.',
        key='sug2',
    ):
      st.session_state.prompt_sugerido = (
          'Minha cabeça está com muitos pensamentos confusos. Pode me ajudar a'
          ' organizá-los com calma?'
      )
      st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

  with col3:
    st.markdown("<div class='suggestion-card-btn'>", unsafe_allow_html=True)
    if st.button(
        '🧘 Exercício de calma\n\nEstou sentindo ansiedade e preciso'
        ' desacelerar.',
        key='sug3',
    ):
      st.session_state.prompt_sugerido = (
          'Estou sentindo uma onda de ansiedade agora. Pode me guiar em uma'
          ' pausa rápida para respirar?'
      )
      st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)

for msg in active_chat['messages']:
  avatar = '✨' if msg['role'] == 'assistant' else '👤'
  with st.chat_message(msg['role'], avatar=avatar):
    st.write(msg['content'])

user_input = st.chat_input('Escreva para a Esther...')

if st.session_state.prompt_sugerido:
  user_input = st.session_state.prompt_sugerido
  st.session_state.prompt_sugerido = None

if user_input:
  active_chat['messages'].append({'role': 'user', 'content': user_input})
  with st.chat_message('user', avatar='👤'):
    st.write(user_input)

  # 1. Carregamento sob demanda do Vectorstore (Lazy Load)
  vectorstore = load_vectorstore()
  docs_text = ''
  if vectorstore:
    try:
      retriever = vectorstore.as_retriever(search_kwargs={'k': 2})
      docs = retriever.invoke(user_input)
      docs_text = '\n\n'.join([doc.page_content for doc in docs])
    except Exception:
      docs_text = ''

  # 2. Pesquisa Web
  web_text = ''
  if checkIfNeedsWebSearch(user_input):
    with st.status(
        '🌐 Pesquisando informações na internet...', expanded=False
    ) as status:
      try:
        search_tool = DuckDuckGoSearchRun()
        web_text = search_tool.run(user_input)
        if web_text and 'no results' not in web_text.lower():
          status.update(
              label='✅ Resultados obtidos da internet!',
              state='complete',
              expanded=False,
          )
        else:
          web_text = 'Nenhum resultado relevante encontrado na pesquisa web.'
          status.update(
              label='⚠️ Nenhum resultado encontrado na web.',
              state='complete',
              expanded=False,
          )
      except Exception as e:
        web_text = f'Erro na conexão de pesquisa: {str(e)}'
        status.update(
            label=f'❌ Falha ao pesquisar na web: {str(e)}',
            state='error',
            expanded=True,
        )

  # 3. Formatação do prompt
  formatted_system_prompt = SYSTEM_PROMPT.format(
      context_docs=docs_text
      or 'Nenhum artigo acadêmico relevante encontrado.',
      context_web=web_text
      or 'Pesquisa na web não foi necessária para esta interação.',
  )

  # 4. Histórico (últimas 8 mensagens)
  past_messages = active_chat['messages'][:-1][-8:]
  history = []
  for msg in past_messages:
    if msg['role'] == 'user':
      history.append(HumanMessage(content=msg['content']))
    elif msg['role'] == 'assistant':
      history.append(AIMessage(content=msg['content']))

  prompt = ChatPromptTemplate.from_messages([
      ('system', formatted_system_prompt),
      MessagesPlaceholder(variable_name='history'),
      ('human', '{input}'),
  ])

  chain = prompt | llm

  with st.chat_message('assistant', avatar='✨'):
    raw_stream = chain.stream({'history': history, 'input': user_input})
    response = st.write_stream(clean_stream_generator(raw_stream))
    active_chat['messages'].append({'role': 'assistant', 'content': response})

  # Título por IA na primeira mensagem
  if active_chat['title'] == 'Nova Conversa':
    active_chat['title'] = generate_title(user_input)

  # Salva apenas a conversa atual criptografada no Firestore do usuário logado
  save_single_chat_to_firestore(
      user_uid, st.session_state.current_chat_id, active_chat, cipher
  )
  st.rerun()