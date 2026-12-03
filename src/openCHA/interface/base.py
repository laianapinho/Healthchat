# openCHA/interface/base.py
import gradio as gr
import logging
import pandas as pd
from typing import List, Tuple, Optional, Any

from openCHA.benchmark_ui_helpers import (
    load_dataset_from_gradio_file,
    run_json_benchmark,
    extract_model_response_from_report,
)
from openCHA.benchmark_evaluator import BenchmarkEvaluator
from openCHA.bertscore_evaluator import BertScoreEvaluator
from openCHA.bertscore_biobert_evaluator import BioBertScoreEvaluator
from openCHA.bertscore_pubmedbert_evaluator import PubMedBertScoreEvaluator
from openCHA.dataset_tools.csv_column_detector import detect_csv_qa_columns
from openCHA.dataset_tools.csv_eval_runner import run_csv_eval
from openCHA.llmjudge import (
    LLMJudgeEvaluator,
    JUDGE_CHOICES,          # ["chatgpt", "deepseek", "gemini"]
    geval_chat,
    geval_arena,
    geval_csv,
    gerar_respostas_csv,            # ← NOVO
    julgar_respostas_arquivo,       # ← NOVO
)

logger = logging.getLogger(__name__)

# ── Critérios do G-EVAL ───────────────────────────────────────────────────────
# Devem ser exatamente as mesmas chaves de CRITERIA em openCHA/llmjudge.py.
GEVAL_CRITERIA = ["corretude", "completude", "seguranca", "clareza", "relevancia"]


def _judge_dropdown():
    """Seletor do juiz (ChatGPT / DeepSeek / Gemini). Usado no Chat, Arena e G-EVAL."""
    return gr.Dropdown(
        label="⚖️ Juiz", choices=JUDGE_CHOICES, value="chatgpt", scale=1)


# ── Design tokens ─────────────────────────────────────────────────────────────
_CSS = """
/* ── Fonte e base ─────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=DM+Mono:wght@400;500&display=swap');

body, .gradio-container {
    font-family: 'Inter', sans-serif !important;
}

/* ── Header ───────────────────────────────────────────────── */
.app-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
    border-radius: 14px;
    padding: 28px 32px;
    margin-bottom: 8px;
    border: 1px solid #1e40af22;
}
.app-header h1 {
    color: #e2e8f0 !important;
    font-size: 1.7rem !important;
    font-weight: 600 !important;
    margin: 0 0 4px 0 !important;
    letter-spacing: -0.3px;
}
.app-header p {
    color: #94a3b8 !important;
    font-size: 0.85rem !important;
    margin: 0 !important;
}

/* ── Accordion de API keys ────────────────────────────────── */
.keys-accordion {
    border: 1px solid #e2e8f0 !important;
    border-radius: 10px !important;
    background: #f8fafc !important;
}

/* ── Abas ─────────────────────────────────────────────────── */
.tab-nav button {
    font-family: 'Inter', sans-serif !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    padding: 8px 14px !important;
    border-radius: 8px 8px 0 0 !important;
    color: #64748b !important;
    border: none !important;
    background: transparent !important;
}
.tab-nav button.selected {
    color: #1d4ed8 !important;
    border-bottom: 2px solid #1d4ed8 !important;
    background: #eff6ff !important;
}

/* ── Botões primários ─────────────────────────────────────── */
.gr-button-primary {
    background: linear-gradient(135deg, #1d4ed8, #2563eb) !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.2px;
    transition: opacity 0.15s !important;
}
.gr-button-primary:hover { opacity: 0.88 !important; }

/* ── Cards de resultado (arena) ───────────────────────────── */
.model-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 16px;
}

/* ── Tabelas ──────────────────────────────────────────────── */
.gr-dataframe table {
    font-family: 'DM Mono', monospace !important;
    font-size: 0.78rem !important;
}
.gr-dataframe th {
    background: #f1f5f9 !important;
    color: #475569 !important;
    font-weight: 500 !important;
    text-transform: uppercase;
    font-size: 0.7rem !important;
    letter-spacing: 0.5px;
}

/* ── Score badges na aba manual ───────────────────────────── */
.score-row {
    display: flex;
    gap: 12px;
    margin-top: 8px;
}
.score-badge {
    background: #eff6ff;
    border: 1px solid #bfdbfe;
    border-radius: 8px;
    padding: 6px 14px;
    font-family: 'DM Mono', monospace;
    font-size: 0.82rem;
    color: #1d4ed8;
    font-weight: 500;
}

/* ── Seção de resultado na aba manual ────────────────────── */
.result-section {
    border-left: 3px solid #1d4ed8;
    padding-left: 12px;
    margin: 6px 0;
}

/* ── Textarea de referência ───────────────────────────────── */
.reference-box textarea {
    background: #fefce8 !important;
    border-color: #fde68a !important;
    font-size: 0.85rem !important;
}

/* ── Status messages ──────────────────────────────────────── */
.status-ok  { color: #16a34a; font-weight: 500; }
.status-err { color: #dc2626; font-weight: 500; }
"""


class Interface:
    """
    Gradio UI com 10 abas:
      1) Chat normal
      2) Comparação Multi-LLM (Arena)
      3) Benchmark JSON
      4) BERTScore — CSV            (português)
      5) BioBERTScore — CSV         (inglês)
      6) BERTScore — Manual
      7) G-EVAL (LLM Juiz)
      8) Gerar respostas            (salva JSON)          ← NOVO
      9) Juiz online                (lê JSON/CSV salvo)   ← NOVO
     10) PubMedBERTScore — CSV      (inglês)

    O juiz do G-EVAL (ChatGPT / DeepSeek / Gemini) pode ser escolhido no
    Chat, na Arena e na aba G-EVAL. A rubrica (PDF/DOCX) é enviada uma vez,
    no topo da página, e vale para todos.
    """

    def __init__(self):
        self.gr = gr
        self._benchmark_loader = None
        self._benchmark_info   = None
        self._bs_evaluator     = BertScoreEvaluator(lang="pt", batch_size=16)
        self._bb_evaluator     = BioBertScoreEvaluator(batch_size=16)
        self._pmb_evaluator    = PubMedBertScoreEvaluator(batch_size=16)
        logger.info("Interface inicializada")

    def prepare_interface(
        self,
        respond,
        reset,
        upload_meta,
        available_tasks: List[str],
        share: bool = False,
        server_port: int = 7860,
    ):
        with self.gr.Blocks(
            theme=gr.themes.Soft(
                primary_hue="blue",
                neutral_hue="slate",
                font=gr.themes.GoogleFont("Inter"),
            ),
            css=_CSS,
            title="HealthChat — openCHA",
        ) as demo:

            # ── Header ────────────────────────────────────────────────────────
            gr.HTML("""
            <div class="app-header">
                <h1>🔷 HealthChat · openCHA</h1>
                <p>Chat · Arena Multi-LLM · Benchmark JSON · BERTScore · BioBERTScore · PubMedBERTScore · G-EVAL · Juiz online</p>
            </div>
            """)

            # ── API Keys ──────────────────────────────────────────────────────
            with gr.Accordion("🔑 API Keys", open=True, elem_classes="keys-accordion"):
                with gr.Row():
                    openai_key   = gr.Textbox(label="OpenAI",   type="password", placeholder="sk-...")
                    serp_key     = gr.Textbox(label="SERP",     type="password", placeholder="...")
                    gemini_key   = gr.Textbox(label="Gemini",   type="password", placeholder="AIza...")
                    deepseek_key = gr.Textbox(label="DeepSeek", type="password", placeholder="...")

            # ── Documento de rubrica (G-EVAL) ─────────────────────────────────
            # Enviado uma vez; usado pelo G-EVAL do Chat, da Arena, da aba G-EVAL
            # e da aba Juiz online.
            # type="filepath" entrega o CAMINHO do arquivo (string), que o
            # rubrica_loader.py sabe ler (PDF ou DOCX).
            with gr.Accordion("📄 Rubrica de avaliação (G-EVAL)", open=True):
                rubrica_docx = gr.File(
                    label="Documento de rubrica (PDF ou DOCX)",
                    file_types=[".pdf", ".docx"], type="filepath")

            with gr.Accordion("⚙️ Configurações do Agente", open=False):
                with gr.Row():
                    use_history    = gr.Checkbox(label="Usar histórico de conversa", value=True)
                    tasks_selector = gr.CheckboxGroup(
                        choices=available_tasks, label="Tasks disponíveis", value=[])

            gr.HTML("<hr style='border:none;border-top:1px solid #e2e8f0;margin:8px 0 16px'>")

            with gr.Tabs():

                # ── ABA 1: CHAT ───────────────────────────────────────────────
                with gr.Tab("💬 Chat"):
                    chatbot = gr.Chatbot(
                        label="Conversa", bubble_full_width=False,
                        height=480, show_copy_button=True)

                    with gr.Row():
                        msg_chat = gr.Textbox(
                            placeholder="Digite sua mensagem...",
                            lines=3, show_label=False, scale=5)
                        with gr.Column(scale=1, min_width=110):
                            btn_send_chat   = gr.Button("Enviar ▶", variant="primary")
                            btn_upload_chat = gr.UploadButton(
                                "📎 Arquivo",
                                file_types=["text","pdf","image","audio","video"])

                    with gr.Row():
                        btn_clear_chat = gr.Button("🗑️ Limpar", variant="secondary")
                        gr.Markdown(
                            "<span style='font-size:11px;color:#94a3b8'>"
                            "Enter envia · Shift+Enter quebra linha</span>")

                    with gr.Accordion("⚖️ G-EVAL — Avaliar última resposta", open=False):
                        # (o gabarito é ignorado nesta versão; campo mantido p/ compatibilidade)
                        chat_gabarito = gr.Textbox(
                            label="Gabarito / resposta esperada (não utilizado)",
                            placeholder="Não é usado nesta etapa do protocolo.",
                            lines=3)
                        with gr.Row():
                            chat_judge = _judge_dropdown()
                            chat_geval_criteria = gr.CheckboxGroup(
                                label="Critérios",
                                choices=GEVAL_CRITERIA,
                                value=GEVAL_CRITERIA,
                                scale=2)
                            btn_geval_chat = gr.Button(
                                "⚖️ Avaliar", variant="secondary", scale=1)
                        chat_geval_result = gr.Dataframe(
                            headers=["criterio","nota","analise"],
                            datatype=["str","number","str"],
                            row_count=6, col_count=(3,"fixed"),
                            wrap=True,
                            label="Notas G-EVAL")
                        chat_geval_status = gr.Markdown()

                    state_chat_history = gr.State([])

                    def render_history(chat_history):
                        return [(u, a) for (u, a) in chat_history if a is not None]

                    def reset_wrapper_chat():
                        try:
                            reset()
                            return [], []
                        except Exception as e:
                            logger.error(f"Erro ao resetar: {e}")
                            return [], []

                    def respond_chat_wrapper(msg, openai, serp, gemini, deepseek,
                                             chat_hist, use_hist, tasks):
                        if not msg or not msg.strip():
                            chat_hist.append((msg, "⚠️ Digite uma mensagem."))
                            return "", chat_hist
                        chat_hist.append((msg, "⏳ Processando..."))
                        yield "", chat_hist
                        try:
                            empty_msg, updated = respond(
                                msg, openai, serp, gemini, deepseek,
                                chat_hist[:-1], use_hist, tasks, False)
                            yield empty_msg, updated
                        except Exception as e:
                            logger.error(f"Erro respond_chat_wrapper: {e}", exc_info=True)
                            chat_hist[-1] = (msg, f"❌ Erro: {str(e)}")
                            yield "", chat_hist

                    def run_geval_chat(chat_hist, gabarito, criteria,
                                       openai, gemini, deepseek, judge, rubrica):
                        return geval_chat(
                            chat_hist=chat_hist, gabarito=gabarito, criteria=criteria,
                            openai_key=openai, gemini_key=gemini,
                            deepseek_key=deepseek, judge=judge,
                            rubrica_docx=rubrica)

                    msg_chat.submit(fn=respond_chat_wrapper,
                        inputs=[msg_chat, openai_key, serp_key, gemini_key, deepseek_key,
                                state_chat_history, use_history, tasks_selector],
                        outputs=[msg_chat, state_chat_history])
                    btn_send_chat.click(fn=respond_chat_wrapper,
                        inputs=[msg_chat, openai_key, serp_key, gemini_key, deepseek_key,
                                state_chat_history, use_history, tasks_selector],
                        outputs=[msg_chat, state_chat_history])
                    state_chat_history.change(fn=render_history,
                        inputs=[state_chat_history], outputs=[chatbot])
                    btn_clear_chat.click(fn=reset_wrapper_chat,
                        inputs=[], outputs=[state_chat_history, chatbot])
                    btn_upload_chat.upload(fn=upload_meta,
                        inputs=[state_chat_history, btn_upload_chat],
                        outputs=[state_chat_history])
                    btn_geval_chat.click(fn=run_geval_chat,
                        inputs=[state_chat_history, chat_gabarito, chat_geval_criteria,
                                openai_key, gemini_key, deepseek_key, chat_judge,
                                rubrica_docx],
                        outputs=[chat_geval_result, chat_geval_status])

                # ── ABA 2: ARENA ──────────────────────────────────────────────
                with gr.Tab("🏟️ Arena Multi-LLM"):
                    gr.Markdown("Compare as respostas dos modelos lado a lado.")

                    with gr.Row():
                        compare_models = gr.CheckboxGroup(
                            label="Modelos",
                            choices=["chatgpt","gemini","deepseek"],
                            value=["chatgpt","gemini"], scale=1)
                        msg_arena = gr.Textbox(
                            placeholder="Digite a pergunta...",
                            lines=4, show_label=False, scale=3)

                    with gr.Accordion("⚖️ G-EVAL — Avaliar respostas", open=False):
                        arena_gabarito = gr.Textbox(
                            label="Gabarito / resposta esperada (não utilizado)",
                            placeholder="Não é usado nesta etapa do protocolo.",
                            lines=2)
                        with gr.Row():
                            arena_judge = _judge_dropdown()
                            arena_geval_criteria = gr.CheckboxGroup(
                                label="Critérios",
                                choices=GEVAL_CRITERIA,
                                value=GEVAL_CRITERIA,
                                scale=3)

                    btn_send_arena = gr.Button("⚔️ Comparar modelos", variant="primary")
                    arena_status   = gr.Markdown()

                    with gr.Row(equal_height=True):
                        card_chatgpt  = gr.Markdown(elem_classes="model-card")
                        card_gemini   = gr.Markdown(elem_classes="model-card")
                        card_deepseek = gr.Markdown(elem_classes="model-card")

                    arena_geval_table = gr.Dataframe(
                        headers=["modelo"] + GEVAL_CRITERIA + ["média"],
                        datatype=["str"] + ["number"] * 6,
                        row_count=3, col_count=(7,"fixed"),
                        label="G-EVAL — Comparação entre modelos",
                        visible=False)

                    def respond_arena(msg, gabarito, criteria, openai, serp, gemini,
                                      deepseek, use_hist, tasks, models, judge, rubrica):
                        # IMPORTANTE: generator (usa yield). Use yield + return.
                        if not msg or not msg.strip():
                            yield "⚠️ Digite uma mensagem.", "", "", "", gr.update(visible=False), []
                            return
                        if not models:
                            yield "⚠️ Selecione pelo menos 1 modelo.", "", "", "", gr.update(visible=False), []
                            return
                        yield f"⏳ Comparando {', '.join(models)}...", "", "", "", gr.update(visible=False), []
                        _, updated_hist = respond(msg, openai, serp, gemini, deepseek,
                                                  [], use_hist, tasks, True, models)
                        report_text = ""
                        if updated_hist and updated_hist[-1] and len(updated_hist[-1]) == 2:
                            report_text = updated_hist[-1][1] or ""

                        def pick(k):
                            return extract_model_response_from_report(report_text, k.upper()) or "—"

                        out_cg = pick("chatgpt")  if "chatgpt"  in models else "—"
                        out_gm = pick("gemini")   if "gemini"   in models else "—"
                        out_ds = pick("deepseek") if "deepseek" in models else "—"

                        responses = {"chatgpt": out_cg, "gemini": out_gm, "deepseek": out_ds}
                        geval_rows, table_visible = geval_arena(
                            pergunta=msg, gabarito=gabarito, criteria=criteria,
                            openai_key=openai, models=models, responses=responses,
                            judge=judge, gemini_key=gemini, deepseek_key=deepseek,
                            rubrica_docx=rubrica)

                        yield (
                            "✅ Pronto.",
                            f"### 🟢 ChatGPT\n\n{out_cg}",
                            f"### 🔵 Gemini\n\n{out_gm}",
                            f"### 🟣 DeepSeek\n\n{out_ds}",
                            table_visible,
                            geval_rows,
                        )

                    btn_send_arena.click(fn=respond_arena,
                        inputs=[msg_arena, arena_gabarito, arena_geval_criteria,
                                openai_key, serp_key, gemini_key, deepseek_key,
                                use_history, tasks_selector, compare_models, arena_judge,
                                rubrica_docx],
                        outputs=[arena_status, card_chatgpt, card_gemini, card_deepseek,
                                 arena_geval_table, arena_geval_table])

                # ── ABA 3: BENCHMARK JSON ─────────────────────────────────────
                with gr.Tab("📁 Benchmark JSON"):
                    gr.Markdown("Envie um JSON, escolha a quantidade de questões e rode o benchmark automático.")

                    file_json     = gr.File(label="Arquivo JSON", file_types=[".json"], type="binary")
                    btn_load      = gr.Button("✅ Carregar JSON", variant="secondary")
                    load_status   = gr.Markdown()

                    with gr.Row():
                        models_bench  = gr.CheckboxGroup(
                            label="Modelos",
                            choices=["chatgpt","gemini","deepseek"],
                            value=["chatgpt","gemini"], scale=2)
                        with gr.Column(scale=1):
                            num_samples   = gr.Slider(
                                minimum=1, maximum=500, value=10, step=1,
                                label="Questões")
                            random_sample = gr.Checkbox(
                                label="🎲 Seleção aleatória", value=False)

                    btn_run      = gr.Button("🚀 Rodar Benchmark", variant="primary")
                    bench_report = gr.Textbox(label="Relatório", lines=20)
                    bench_table  = gr.Dataframe(
                        headers=["id","expected","chatgpt","gemini","deepseek",
                                 "ok_chatgpt","ok_gemini","ok_deepseek"],
                        datatype=["str"]*8, row_count=5,
                        col_count=(8,"fixed"), wrap=True)

                    def do_load(file_obj):
                        try:
                            loader, info = load_dataset_from_gradio_file(file_obj)
                            self._benchmark_loader = loader
                            self._benchmark_info   = info
                            stats = info["stats"]
                            return (
                                f"✅ **Carregado!** · "
                                f"Total: **{stats.get('total_items')}** · "
                                f"Tipo: **{info.get('dataset_type','').upper()}** · "
                                f"Pergunta: `{info['mapping'].get('question_field')}` · "
                                f"Resposta: `{info['mapping'].get('answer_field')}`"
                            )
                        except Exception as e:
                            logger.error(f"Erro load JSON: {e}", exc_info=True)
                            return f"❌ Erro ao carregar: {e}"

                    def do_run(file_obj, models, n, rnd, openai, serp, gemini, deepseek,
                               use_hist, tasks):
                        if self._benchmark_loader is None:
                            loader, info = load_dataset_from_gradio_file(file_obj)
                            self._benchmark_loader = loader
                            self._benchmark_info   = info

                        def run_single_question(question, use_multi_llm=True,
                                                compare_models=None):
                            _empty, updated_hist = respond(
                                question, openai, serp, gemini, deepseek,
                                [], use_hist, tasks, True, compare_models)
                            if updated_hist and updated_hist[-1] and len(updated_hist[-1]) == 2:
                                return updated_hist[-1][1] or ""
                            return ""

                        report, rows = run_json_benchmark(
                            run_single_question=run_single_question,
                            loader=self._benchmark_loader,
                            models=models, num_samples=int(n), show_per_question=True)

                        evaluator = BenchmarkEvaluator()
                        def ok_flag(dataset_type, expected, answer):
                            if (dataset_type or "").lower().strip() != "closed":
                                return ""
                            return "✅" if evaluator.extract_answer(answer) == \
                                          str(expected).strip().lower() else "❌"

                        table_rows = []
                        for r in rows:
                            ds_type  = str(r.get("dataset_type",""))
                            expected = r.get("expected","")
                            cg, gm, ds = r.get("chatgpt",""), r.get("gemini",""), r.get("deepseek","")
                            table_rows.append([
                                str(r.get("id","")), str(expected),
                                str(cg), str(gm), str(ds),
                                ok_flag(ds_type, expected, str(cg)),
                                ok_flag(ds_type, expected, str(gm)),
                                ok_flag(ds_type, expected, str(ds)),
                            ])
                        return report, table_rows

                    btn_load.click(fn=do_load, inputs=[file_json], outputs=[load_status])
                    btn_run.click(fn=do_run,
                        inputs=[file_json, models_bench, num_samples, random_sample,
                                openai_key, serp_key, gemini_key, deepseek_key,
                                use_history, tasks_selector],
                        outputs=[bench_report, bench_table])

                # ── ABA 4: BENCHMARK CSV + BERTSCORE (PORTUGUÊS) ──────────────
                with gr.Tab("📊 BERTScore — CSV"):
                    gr.Markdown(
                        "Avaliação em **português**. O CSV pode ser: "
                        "**PubMedQA** (`question_pt`, `context_pt`, `long_answer_pt`, `final_decision`), "
                        "**LiveQA/MedQuAD** (`question_pt`, `answer_pt`) ou **MedPT** "
                        "(`question`, `answer`). Selecione os modelos e calcule P/R/F1.")

                    with gr.Row():
                        file_csv = gr.File(
                            label="Arquivo CSV",
                            file_types=[".csv"], type="filepath", scale=2)
                        models_select = gr.CheckboxGroup(
                            label="Modelos",
                            choices=["chatgpt","gemini","deepseek"],
                            value=["chatgpt","gemini","deepseek"], scale=1)

                    with gr.Row():
                        csv_num_samples = gr.Slider(
                            minimum=1, maximum=500, value=1, step=1,
                            label="Quantidade de questões", scale=2)
                        csv_random = gr.Checkbox(
                            label="🎲 Seleção aleatória", value=False, scale=1)

                    btn_run_csv = gr.Button("🚀 Rodar Benchmark", variant="primary")
                    csv_status  = gr.Markdown()
                    csv_table   = gr.Dataframe(
                        headers=["pergunta","modelo","resposta","P","R","F1"],
                        datatype=["str","str","str","number","number","number"],
                        row_count=5, col_count=(6,"fixed"), wrap=True,
                        label="Resultados BERTScore")

                    def run_csv_benchmark(file_path, selected_models, n_samples, use_random,
                                          openai, serp, gemini, deepseek, use_hist, tasks):
                        return run_csv_eval(
                            file_path, selected_models, n_samples, use_random,
                            openai, serp, gemini, deepseek, use_hist, tasks,
                            respond=respond,
                            extract_fn=extract_model_response_from_report,
                            evaluator=self._bs_evaluator,
                            lang="pt")

                    btn_run_csv.click(
                        fn=run_csv_benchmark,
                        inputs=[file_csv, models_select, csv_num_samples, csv_random,
                                openai_key, serp_key, gemini_key, deepseek_key,
                                use_history, tasks_selector],
                        outputs=[csv_status, csv_table])

                # ── ABA 4.1: BENCHMARK CSV + BIOBERTSCORE (INGLÊS) ───────────
                with gr.Tab("🧬 BioBERTScore — CSV"):
                    gr.Markdown(
                        "Mesmo fluxo do BERTScore, mas em **inglês** e usando o **BioBERT** "
                        "(`dmis-lab/biobert-base-cased-v1.2`) como modelo de embeddings. "
                        "O CSV pode ser: **PubMedQA** (`question`, `context`, `long_answer`, "
                        "`final_decision`), **LiveQA/MedQuAD** (`question`, `answer`) ou "
                        "**MedPT traduzido** (`question_en`, `answer_en`).")

                    with gr.Row():
                        file_csv_bb = gr.File(
                            label="Arquivo CSV",
                            file_types=[".csv"], type="filepath", scale=2)
                        models_select_bb = gr.CheckboxGroup(
                            label="Modelos",
                            choices=["chatgpt","gemini","deepseek"],
                            value=["chatgpt","gemini","deepseek"], scale=1)

                    with gr.Row():
                        csv_num_samples_bb = gr.Slider(
                            minimum=1, maximum=500, value=1, step=1,
                            label="Quantidade de questões", scale=2)
                        csv_random_bb = gr.Checkbox(
                            label="🎲 Seleção aleatória", value=False, scale=1)

                    btn_run_csv_bb = gr.Button("🧬 Rodar Benchmark (BioBERT)", variant="primary")
                    csv_status_bb  = gr.Markdown()
                    csv_table_bb   = gr.Dataframe(
                        headers=["pergunta","modelo","resposta","P","R","F1"],
                        datatype=["str","str","str","number","number","number"],
                        row_count=5, col_count=(6,"fixed"), wrap=True,
                        label="Resultados BioBERTScore")

                    def run_csv_benchmark_biobert(file_path, selected_models, n_samples, use_random,
                                                  openai, serp, gemini, deepseek, use_hist, tasks):
                        return run_csv_eval(
                            file_path, selected_models, n_samples, use_random,
                            openai, serp, gemini, deepseek, use_hist, tasks,
                            respond=respond,
                            extract_fn=extract_model_response_from_report,
                            evaluator=self._bb_evaluator,
                            lang="en")

                    btn_run_csv_bb.click(
                        fn=run_csv_benchmark_biobert,
                        inputs=[file_csv_bb, models_select_bb, csv_num_samples_bb, csv_random_bb,
                                openai_key, serp_key, gemini_key, deepseek_key,
                                use_history, tasks_selector],
                        outputs=[csv_status_bb, csv_table_bb])

                # ── ABA 5: BERTSCORE MANUAL ───────────────────────────────────
                with gr.Tab("🎯 BERTScore — Manual"):
                    gr.Markdown(
                        "Digite a pergunta, a resposta de referência e compare "
                        "os modelos com BERTScore em tempo real.")

                    with gr.Row():
                        with gr.Column(scale=1):
                            manual_question = gr.Textbox(
                                label="❓ Pergunta",
                                placeholder="Ex: Tenho febre há 3 dias, o que fazer?",
                                lines=4)
                            manual_reference = gr.Textbox(
                                label="📋 Resposta de referência (gabarito)",
                                placeholder="Digite aqui a resposta esperada / gabarito médico...",
                                lines=6,
                                elem_classes="reference-box")
                            manual_models = gr.CheckboxGroup(
                                label="Modelos a avaliar",
                                choices=["chatgpt","gemini","deepseek"],
                                value=["chatgpt","gemini","deepseek"])
                            btn_run_manual = gr.Button(
                                "🎯 Calcular BERTScore", variant="primary")

                        with gr.Column(scale=1):
                            gr.Markdown("### Resultados")
                            manual_status = gr.Markdown(
                                value="_Aguardando avaliação..._")

                            manual_table = gr.Dataframe(
                                headers=["Modelo","Precisão (P)","Recall (R)","F1"],
                                datatype=["str","number","number","number"],
                                row_count=3, col_count=(4,"fixed"),
                                label="BERTScore por modelo")

                            gr.Markdown("### Respostas geradas")
                            manual_resp_chatgpt  = gr.Textbox(
                                label="🟢 ChatGPT",  lines=5, interactive=False)
                            manual_resp_gemini   = gr.Textbox(
                                label="🔵 Gemini",   lines=5, interactive=False)
                            manual_resp_deepseek = gr.Textbox(
                                label="🟣 DeepSeek", lines=5, interactive=False)

                    def run_manual_bertscore(
                        question, reference, selected_models,
                        openai, serp, gemini, deepseek, use_hist, tasks
                    ):
                        if not question or not question.strip():
                            return ("❌ Digite uma pergunta.", [], "", "", "")
                        if not reference or not reference.strip():
                            return ("❌ Digite a resposta de referência (gabarito).", [], "", "", "")
                        if not selected_models:
                            return ("❌ Selecione pelo menos 1 modelo.", [], "", "", "")

                        try:
                            _, updated_hist = respond(
                                question, openai, serp, gemini, deepseek,
                                [], use_hist, tasks, True, selected_models)
                            report_text = ""
                            if updated_hist and updated_hist[-1] and \
                                    len(updated_hist[-1]) == 2:
                                report_text = updated_hist[-1][1] or ""
                        except Exception as e:
                            return f"❌ Erro ao gerar respostas: {e}", [], "", "", ""

                        model_responses = {}
                        for model in selected_models:
                            model_responses[model] = extract_model_response_from_report(
                                report_text, model.upper()) or ""

                        table_rows = []
                        records    = []
                        for model in selected_models:
                            response_text = model_responses.get(model, "")
                            record = self._bs_evaluator.build_record(
                                pergunta=question,
                                modelo=model,
                                resposta=response_text,
                                reference=reference,
                            )
                            records.append(record)
                            table_rows.append([
                                model.upper(),
                                record["P"],
                                record["R"],
                                record["F1"],
                            ])

                        BertScoreEvaluator.save(records)

                        summary = self._bs_evaluator.summarize(
                            records, selected_models, 1)

                        best = max(records, key=lambda r: r["F1"])
                        status_md = (
                            f"{summary}\n\n"
                            f"🏆 **Melhor F1:** `{best['modelo'].upper()}` "
                            f"→ **{best['F1']:.4f}**\n\n"
                            f"✅ Resultado salvo em `results_multillm.json`"
                        )

                        return (
                            status_md,
                            table_rows,
                            model_responses.get("chatgpt",  "— não selecionado —"),
                            model_responses.get("gemini",   "— não selecionado —"),
                            model_responses.get("deepseek", "— não selecionado —"),
                        )

                    btn_run_manual.click(
                        fn=run_manual_bertscore,
                        inputs=[
                            manual_question, manual_reference, manual_models,
                            openai_key, serp_key, gemini_key, deepseek_key,
                            use_history, tasks_selector,
                        ],
                        outputs=[
                            manual_status, manual_table,
                            manual_resp_chatgpt, manual_resp_gemini, manual_resp_deepseek,
                        ])

                # ── ABA 6: G-EVAL (LLM JUIZ) ──────────────────────────────────
                with gr.Tab("🏛️ G-EVAL (LLM Juiz)"):
                    gr.Markdown(
                        "Avalia as respostas dos modelos com um LLM como juiz "
                        "(**ChatGPT, DeepSeek ou Gemini**), usando 5 critérios: "
                        "**corretude, completude, segurança, clareza e relevância**, "
                        "conforme a rubrica de cardiologia enviada em "
                        "**📄 Rubrica de avaliação** (topo da página).\n\n"
                        "Em português ele usa as colunas `_pt` (ou `question`/`answer` "
                        "no MedPT).")

                    with gr.Row():
                        geval_file_csv = gr.File(
                            label="Arquivo CSV",
                            file_types=[".csv"], type="filepath", scale=2)
                        geval_models = gr.CheckboxGroup(
                            label="Modelos a avaliar",
                            choices=["chatgpt","gemini","deepseek"],
                            value=["chatgpt","gemini","deepseek"], scale=1)

                    with gr.Row():
                        geval_num_samples = gr.Slider(
                            minimum=1, maximum=100, value=1, step=1,
                            label="Quantidade de questões", scale=2)
                        geval_random = gr.Checkbox(
                            label="🎲 Seleção aleatória", value=False, scale=1)

                    with gr.Row():
                        geval_judge = _judge_dropdown()
                        geval_lang = gr.Dropdown(
                            label="Idioma dos dados",
                            choices=["pt", "en"],
                            value="pt", scale=1)
                        geval_criteria = gr.CheckboxGroup(
                            label="Critérios",
                            choices=GEVAL_CRITERIA,
                            value=GEVAL_CRITERIA,
                            scale=2)

                    btn_run_geval = gr.Button("⚖️ Avaliar com G-EVAL", variant="primary")
                    geval_status  = gr.Markdown()
                    geval_table   = gr.Dataframe(
                        headers=["pergunta","modelo"] + GEVAL_CRITERIA + ["media"],
                        datatype=["str","str"] + ["number"] * 6,
                        row_count=5, col_count=(8,"fixed"), wrap=True,
                        label="Resultados G-EVAL")

                    def run_geval_benchmark(
                        file_path, selected_models, n_samples, use_random,
                        judge, selected_criteria,
                        openai, serp, gemini, deepseek, use_hist, tasks, lang, rubrica
                    ):
                        return geval_csv(
                            file_path=file_path,
                            selected_models=selected_models,
                            n_samples=n_samples, use_random=use_random,
                            judge=judge,
                            selected_criteria=selected_criteria,
                            openai_key=openai, serp_key=serp,
                            gemini_key=gemini, deepseek_key=deepseek,
                            use_hist=use_hist, tasks=tasks,
                            respond_fn=respond,
                            extract_fn=extract_model_response_from_report,
                            lang=lang,
                            rubrica_docx=rubrica,
                        )

                    btn_run_geval.click(
                        fn=run_geval_benchmark,
                        inputs=[
                            geval_file_csv, geval_models, geval_num_samples, geval_random,
                            geval_judge, geval_criteria,
                            openai_key, serp_key, gemini_key, deepseek_key,
                            use_history, tasks_selector, geval_lang,
                            rubrica_docx,
                        ],
                        outputs=[geval_status, geval_table])

                # ── ABA 7 (NOVA): GERAR RESPOSTAS (salva JSON) ────────────────
                with gr.Tab("📝 Gerar respostas"):
                    gr.Markdown(
                        "Envie o CSV de questões, escolha os modelos e gere as respostas. "
                        "Elas são salvas em um **JSON** que pode ser usado na aba "
                        "**⚖️ Juiz online**.")
                    with gr.Row():
                        gen_csv = gr.File(label="CSV de questões",
                                          file_types=[".csv"], type="filepath", scale=2)
                        gen_models = gr.CheckboxGroup(
                            label="Modelos que vão responder",
                            choices=["chatgpt", "gemini", "deepseek"],
                            value=["chatgpt", "gemini", "deepseek"], scale=1)
                    with gr.Row():
                        gen_n = gr.Slider(minimum=1, maximum=500, value=10, step=1,
                                          label="Quantidade de questões", scale=2)
                        gen_random = gr.Checkbox(label="🎲 Seleção aleatória", value=False)
                        gen_lang = gr.Dropdown(label="Idioma dos dados",
                                               choices=["pt", "en"], value="pt")
                    btn_gen = gr.Button("📝 Gerar e salvar respostas", variant="primary")
                    gen_status = gr.Markdown()
                    gen_file = gr.File(label="JSON gerado (download)", interactive=False)
                    gen_table = gr.Dataframe(
                        headers=["id", "pergunta", "modelo", "resposta"],
                        datatype=["number", "str", "str", "str"],
                        row_count=5, col_count=(4, "fixed"), wrap=True)

                # ── ABA 8 (NOVA): JUIZ ONLINE (lê o JSON/CSV de respostas) ────
                with gr.Tab("⚖️ Juiz online"):
                    gr.Markdown(
                        "Envie o **JSON gerado** (ou um CSV com `pergunta`, `modelo`, "
                        "`resposta`) e escolha **um ou mais modelos como juízes**. "
                        "Usa a rubrica enviada no topo da página.")
                    with gr.Row():
                        judge_file = gr.File(label="JSON/CSV de respostas",
                                             file_types=[".json", ".csv"],
                                             type="filepath", scale=2)
                        judge_models = gr.CheckboxGroup(
                            label="⚖️ Juízes",
                            choices=JUDGE_CHOICES, value=["chatgpt"], scale=1)
                    with gr.Row():
                        judge_criteria = gr.CheckboxGroup(
                            label="Critérios", choices=GEVAL_CRITERIA,
                            value=GEVAL_CRITERIA, scale=3)
                        judge_max = gr.Number(label="Máx. respostas (0 = todas)",
                                              value=0, precision=0, scale=1)
                    btn_judge = gr.Button("⚖️ Julgar respostas", variant="primary")
                    judge_status = gr.Markdown()
                    judge_table = gr.Dataframe(
                        headers=["pergunta", "modelo", "juiz"] + GEVAL_CRITERIA + ["media"],
                        datatype=["str", "str", "str"] + ["number"] * 6,
                        row_count=5, col_count=(9, "fixed"), wrap=True,
                        label="Notas dos juízes")

                    def run_gerar(file_path, models, n, rnd, lang,
                                  openai, serp, gemini, deepseek, use_hist, tasks):
                        status, rows, path = gerar_respostas_csv(
                            file_path, models, n, rnd, openai, serp, gemini, deepseek,
                            use_hist, tasks, respond_fn=respond,
                            extract_fn=extract_model_response_from_report, lang=lang)
                        # devolve o mesmo arquivo para a aba do juiz já preenchido
                        return status, rows, path, path

                    def run_julgar(file_path, judges, criteria, max_items,
                                   openai, gemini, deepseek, rubrica):
                        return julgar_respostas_arquivo(
                            file_path, judges, criteria, openai, gemini, deepseek,
                            rubrica_docx=rubrica,
                            max_items=int(max_items) if max_items else None)

                    btn_gen.click(
                        fn=run_gerar,
                        inputs=[gen_csv, gen_models, gen_n, gen_random, gen_lang,
                                openai_key, serp_key, gemini_key, deepseek_key,
                                use_history, tasks_selector],
                        outputs=[gen_status, gen_table, gen_file, judge_file])

                    btn_judge.click(
                        fn=run_julgar,
                        inputs=[judge_file, judge_models, judge_criteria, judge_max,
                                openai_key, gemini_key, deepseek_key, rubrica_docx],
                        outputs=[judge_status, judge_table])

                # ── ABA 9: BENCHMARK CSV + PUBMEDBERTSCORE (INGLÊS) ──────────
                with gr.Tab("🧬 PubMedBERTScore — CSV"):
                    gr.Markdown(
                        "Mesmo fluxo do BERTScore, mas em **inglês** e usando o **PubMedBERT** "
                        "(`microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext`) "
                        "como modelo de embeddings. O CSV pode ser: **PubMedQA** (`question`, "
                        "`context`, `long_answer`, `final_decision`), **LiveQA/MedQuAD** "
                        "(`question`, `answer`) ou **MedPT traduzido** (`question_en`, `answer_en`).")

                    with gr.Row():
                        file_csv_pmb = gr.File(
                            label="Arquivo CSV",
                            file_types=[".csv"], type="filepath", scale=2)
                        models_select_pmb = gr.CheckboxGroup(
                            label="Modelos",
                            choices=["chatgpt","gemini","deepseek"],
                            value=["chatgpt","gemini","deepseek"], scale=1)

                    with gr.Row():
                        csv_num_samples_pmb = gr.Slider(
                            minimum=1, maximum=500, value=1, step=1,
                            label="Quantidade de questões", scale=2)
                        csv_random_pmb = gr.Checkbox(
                            label="🎲 Seleção aleatória", value=False, scale=1)

                    btn_run_csv_pmb = gr.Button("🧬 Rodar Benchmark (PubMedBERT)", variant="primary")
                    csv_status_pmb  = gr.Markdown()
                    csv_table_pmb   = gr.Dataframe(
                        headers=["pergunta","modelo","resposta","P","R","F1"],
                        datatype=["str","str","str","number","number","number"],
                        row_count=5, col_count=(6,"fixed"), wrap=True,
                        label="Resultados PubMedBERTScore")

                    def run_csv_benchmark_pubmedbert(file_path, selected_models, n_samples, use_random,
                                                     openai, serp, gemini, deepseek, use_hist, tasks):
                        return run_csv_eval(
                            file_path, selected_models, n_samples, use_random,
                            openai, serp, gemini, deepseek, use_hist, tasks,
                            respond=respond,
                            extract_fn=extract_model_response_from_report,
                            evaluator=self._pmb_evaluator,
                            lang="en")

                    btn_run_csv_pmb.click(
                        fn=run_csv_benchmark_pubmedbert,
                        inputs=[file_csv_pmb, models_select_pmb, csv_num_samples_pmb, csv_random_pmb,
                                openai_key, serp_key, gemini_key, deepseek_key,
                                use_history, tasks_selector],
                        outputs=[csv_status_pmb, csv_table_pmb])

            demo.launch(
                share=share,
                server_port=server_port,
                server_name="0.0.0.0",
                show_error=True)