from flask import Flask, render_template, request, jsonify
import os
import tempfile
import shutil
from werkzeug.utils import secure_filename
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA
from dotenv import load_dotenv
import uuid
from datetime import datetime
import threading
from evaluations import run_rag_evaluations as evals
from langsmith.evaluation import evaluate as ls_evaluate
from langsmith import Client as LangsmithClient
import csv
import json

# Load environment variables
load_dotenv()

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'
app.secret_key = 'your-secret-key-here'

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global variables for session management
sessions = {}
uploaded_files = []  # Track all uploaded files
evaluation_jobs = {}  # Track evaluation runs
evaluation_state = {"last_dataset_name": "RAG Eval Q&A"}

class RAGSession:
    def __init__(self):
        self.vector_db = None
        self.qa_chain = None
        self.pdf_path = None
        self.status = "ready"
        self.conversation_history = []

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/evaluation')
def evaluation_page():
    # Prepare available files from active sessions
    available_files = []
    for file_info in uploaded_files:
        session_id = file_info.get('session_id')
        session = sessions.get(session_id)
        if not session or not session.pdf_path:
            continue
        available_files.append({
            'session_id': session_id,
            'filename': file_info.get('filename'),
            'original_filename': file_info.get('original_filename'),
            'status': file_info.get('status'),
            'pdf_path': session.pdf_path,
        })

    return render_template('evaluation.html', available_files=available_files, current_dataset=evaluation_state.get('last_dataset_name'))

def run_evaluation_job(job_id: str, pdf_path: str, dataset_name: str):
    try:
        evaluation_jobs[job_id]['status'] = 'running'
        evaluation_jobs[job_id]['log'].append('Starting evaluation...')
        evaluation_jobs[job_id]['log'].append(f"Dataset: {dataset_name}")
        evaluation_jobs[job_id]['log'].append('Building RAG bot...')

        # Build RAG bot for the selected PDF
        rag_bot = evals.build_rag_bot(pdf_path)

        def target_func(input_row):
            return rag_bot(input_row['question'])

        # Run evaluators per tutorial
        evaluators_list = [
            evals.make_correctness_evaluator(),
            evals.make_relevance_evaluator(),
            evals.make_groundedness_evaluator(),
            evals.make_retrieval_relevance_evaluator(),
        ]
        # Prefer positional call for broader version compatibility (avoids TypeError logs)
        try:
            results = ls_evaluate(
                target_func,
                dataset_name,
                evaluators_list,
                experiment_prefix='rag-doc-evals-ui',
                metadata={'source': 'flask-ui'},
                max_concurrency=4
            )
        except TypeError:
            # Fallback to keyword arguments if needed (older/newer SDKs)
            try:
                results = ls_evaluate(
                    target=target_func,
                    data=dataset_name,
                    evaluators=evaluators_list,
                    experiment_prefix='rag-doc-evals-ui',
                    metadata={'source': 'flask-ui'},
                    max_concurrency=4
                )
            except TypeError:
                results = ls_evaluate(
                    target=target_func,
                    data=dataset_name,
                    evaluators=evaluators_list,
                    experiment_prefix='rag-doc-evals-ui',
                    metadata={'source': 'flask-ui'}
                )

        evaluation_jobs[job_id]['status'] = 'completed'
        evaluation_jobs[job_id]['result'] = {
            'message': 'Evaluation complete. View results in LangSmith UI.',
            'dataset': dataset_name,
            'pdf_path': pdf_path,
        }
    except Exception as e:
        evaluation_jobs[job_id]['status'] = 'error'
        evaluation_jobs[job_id]['error'] = str(e)
        evaluation_jobs[job_id]['log'].append(f"Error: {e}")

@app.route('/evaluation/run', methods=['POST'])
def evaluation_run():
    try:
        data = request.get_json()
        session_id = data.get('session_id')
        pdf_path = data.get('pdf_path')
        dataset_name = evaluation_state.get('last_dataset_name') or 'RAG Eval Q&A'

        if session_id:
            session = sessions.get(session_id)
            if not session or not session.pdf_path:
                return jsonify({'error': 'Invalid session or no PDF found'}), 400
            pdf_path = session.pdf_path

        if not pdf_path or not os.path.exists(pdf_path):
            return jsonify({'error': 'Valid pdf_path is required'}), 400

        # Ensure dataset exists
        client = LangsmithClient()
        try:
            client.read_dataset(dataset_name=dataset_name)
        except Exception:
            ds = client.create_dataset(dataset_name)
            client.create_examples(inputs=[{"question": "What is the document about?"}], outputs=[{"answer": "Summary of the document"}], dataset_id=ds.id)

        job_id = str(uuid.uuid4())
        evaluation_jobs[job_id] = {'status': 'queued', 'log': [], 'result': None}
        threading.Thread(target=run_evaluation_job, args=(job_id, pdf_path, dataset_name), daemon=True).start()
        return jsonify({'job_id': job_id, 'status': 'queued'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/evaluation/status/<job_id>')
def evaluation_status(job_id):
    job = evaluation_jobs.get(job_id)
    if not job:
        return jsonify({'error': 'Invalid job id'}), 400
    return jsonify(job)

@app.route('/evaluation/dataset/upload', methods=['POST'])
def evaluation_dataset_upload():
    try:
        dataset_name = request.form.get('dataset_name', 'RAG Eval Q&A').strip() or 'RAG Eval Q&A'
        file = request.files.get('file')
        if not file:
            return jsonify({'error': 'No file provided'}), 400

        # Read CSV content
        content = file.read().decode('utf-8', errors='ignore')
        reader = csv.DictReader(content.splitlines())
        inputs, outputs = [], []
        count = 0
        for row in reader:
            question = (row.get('question') or '').strip()
            answer = (row.get('answer') or '').strip()
            if not question:
                continue
            inputs.append({'question': question})
            # Only add outputs if provided
            outputs.append({'answer': answer} if answer else {})
            count += 1

        if count == 0:
            return jsonify({'error': 'CSV must contain at least one row with a question column'}), 400

        client = LangsmithClient()
        try:
            dataset = client.read_dataset(dataset_name=dataset_name)
        except Exception:
            dataset = client.create_dataset(dataset_name)

        client.create_examples(inputs=inputs, outputs=outputs, dataset_id=dataset.id)
        evaluation_state['last_dataset_name'] = dataset_name

        return jsonify({'status': 'ok', 'dataset_name': dataset_name, 'num_examples': count})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/evaluation/dataset/generate', methods=['POST'])
def evaluation_dataset_generate():
    try:
        data = request.get_json(force=True)
        dataset_name = (data.get('dataset_name') or 'RAG Eval Q&A').strip() or 'RAG Eval Q&A'
        # Optional: tie questions to a session/document context in the future
        seed_examples = [
            ("What is the document about?", "Summary of the document"),
            ("List the key topics covered.", "Key topics are ..."),
            ("Provide a short synopsis.", "The document discusses ..."),
        ]

        inputs = [{ 'question': q } for q, _ in seed_examples]
        outputs = [{ 'answer': a } for _, a in seed_examples]

        client = LangsmithClient()
        try:
            dataset = client.read_dataset(dataset_name=dataset_name)
        except Exception:
            dataset = client.create_dataset(dataset_name)

        client.create_examples(inputs=inputs, outputs=outputs, dataset_id=dataset.id)
        evaluation_state['last_dataset_name'] = dataset_name
        return jsonify({'status': 'ok', 'dataset_name': dataset_name, 'num_examples': len(seed_examples)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/evaluation/dataset/upload_json', methods=['POST'])
def evaluation_dataset_upload_json():
    try:
        dataset_name = (request.form.get('dataset_name') or evaluation_state.get('last_dataset_name') or 'RAG Eval Q&A').strip()
        file = request.files.get('file')
        if not file:
            return jsonify({'error': 'No file provided'}), 400

        content_str = file.read().decode('utf-8', errors='ignore')
        try:
            data = json.loads(content_str)
        except Exception as je:
            return jsonify({'error': f'Invalid JSON: {je}'}), 400

        inputs, outputs = [], []

        def add_example(question_val, answer_val=None):
            question_val = (question_val or '').strip()
            if not question_val:
                return
            inputs.append({'question': question_val})
            outputs.append({'answer': (answer_val or '').strip()} if answer_val else {})

        def process_item(item):
            if not isinstance(item, dict):
                return
            if 'inputs' in item:
                q = (item.get('inputs') or {}).get('question')
                out = item.get('outputs') or {}
                a = None
                if isinstance(out, dict):
                    a = out.get('answer')
                add_example(q, a)
            else:
                q = item.get('question')
                a = item.get('answer')
                add_example(q, a)

        if isinstance(data, list):
            for it in data:
                process_item(it)
        elif isinstance(data, dict):
            if 'examples' in data and isinstance(data['examples'], list):
                for it in data['examples']:
                    process_item(it)
            elif isinstance(data.get('inputs'), list) and isinstance(data.get('outputs'), list):
                for inp, out in zip(data['inputs'], data['outputs']):
                    q = (inp or {}).get('question') if isinstance(inp, dict) else None
                    a = (out or {}).get('answer') if isinstance(out, dict) else None
                    add_example(q, a)
            else:
                process_item(data)
        else:
            return jsonify({'error': 'Unsupported JSON structure'}), 400

        if not inputs:
            return jsonify({'error': 'No valid examples found in JSON'}), 400

        client = LangsmithClient()
        try:
            dataset = client.read_dataset(dataset_name=dataset_name)
        except Exception:
            dataset = client.create_dataset(dataset_name)
        client.create_examples(inputs=inputs, outputs=outputs, dataset_id=dataset.id)

        evaluation_state['last_dataset_name'] = dataset_name
        return jsonify({'status': 'ok', 'dataset_name': dataset_name, 'num_examples': len(inputs)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/upload', methods=['POST'])
def upload_file():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not file.filename.lower().endswith('.pdf'):
            return jsonify({'error': 'Only PDF files are allowed'}), 400
        
        # Generate session ID
        session_id = str(uuid.uuid4())
        sessions[session_id] = RAGSession()
        
        # Save file
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{session_id}_{filename}")
        file.save(file_path)
        
        # Add to uploaded files list
        file_info = {
            'session_id': session_id,
            'filename': filename,
            'original_filename': file.filename,
            'upload_time': datetime.now().isoformat(),
            'file_size': os.path.getsize(file_path),
            'status': 'processing'
        }
        uploaded_files.append(file_info)
        
        sessions[session_id].pdf_path = file_path
        sessions[session_id].status = "processing"
        
        # Build database in background
        import threading
        threading.Thread(target=build_database, args=(session_id,), daemon=True).start()
        
        return jsonify({
            'session_id': session_id,
            'filename': filename,
            'status': 'uploaded'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def build_database(session_id):
    """Build vector database from PDF"""
    try:
        session = sessions[session_id]
        session.status = "building_database"
        
        # Load PDF
        loader = PyPDFLoader(session.pdf_path)
        documents = loader.load()
        
        # Split documents
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        splits = text_splitter.split_documents(documents)
        
        # Create vector database
        embeddings = OpenAIEmbeddings()
        session.vector_db = Chroma.from_documents(
            documents=splits,
            embedding=embeddings,
            persist_directory=f"./chroma_db_{session_id}"
        )
        
        # Create QA chain
        llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)
        session.qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=session.vector_db.as_retriever(search_kwargs={"k": 3})
        )
        
        session.status = "ready"
        
        # Update file status in uploaded_files
        for file_info in uploaded_files:
            if file_info['session_id'] == session_id:
                file_info['status'] = 'ready'
                break
        
    except Exception as e:
        session.status = "error"
        
        # Update file status in uploaded_files
        for file_info in uploaded_files:
            if file_info['session_id'] == session_id:
                file_info['status'] = 'error'
                break
                
        print(f"Error building database: {str(e)}")

@app.route('/ask', methods=['POST'])
def ask_question():
    try:
        data = request.get_json()
        session_id = data.get('session_id')
        question = data.get('question', '').strip()
        
        if not session_id or session_id not in sessions:
            return jsonify({'error': 'Invalid session'}), 400
        
        if not question:
            return jsonify({'error': 'Question is required'}), 400
        
        session = sessions[session_id]
        
        if session.status != "ready":
            return jsonify({'error': 'Database not ready yet'}), 400
        
        if not session.qa_chain:
            return jsonify({'error': 'No QA chain available'}), 400
        
        # Get answer
        result = session.qa_chain.invoke({"query": question})
        answer = result["result"]
        
        # Add to conversation history
        conversation_entry = {
            'id': len(session.conversation_history) + 1,
            'question': question,
            'answer': answer,
            'timestamp': datetime.now().isoformat()
        }
        session.conversation_history.append(conversation_entry)
        
        return jsonify({
            'answer': answer,
            'question': question,
            'conversation_id': conversation_entry['id']
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/status/<session_id>')
def get_status(session_id):
    if session_id not in sessions:
        return jsonify({'error': 'Invalid session'}), 400
    
    session = sessions[session_id]
    return jsonify({'status': session.status})

@app.route('/history/<session_id>')
def get_history(session_id):
    if session_id not in sessions:
        return jsonify({'error': 'Invalid session'}), 400
    
    session = sessions[session_id]
    return jsonify({
        'history': session.conversation_history,
        'total_questions': len(session.conversation_history)
    })

@app.route('/files')
def get_uploaded_files():
    return jsonify({
        'files': uploaded_files,
        'total_files': len(uploaded_files)
    })

@app.route('/switch_session/<session_id>')
def switch_session(session_id):
    if session_id not in sessions:
        return jsonify({'error': 'Invalid session'}), 400
    
    session = sessions[session_id]
    if session.status != "ready":
        return jsonify({'error': 'Session not ready'}), 400
    
    return jsonify({
        'session_id': session_id,
        'status': 'ready',
        'message': 'Session switched successfully'
    })

if __name__ == '__main__':
    # Check for OpenAI API key
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: Please set your OPENAI_API_KEY in the .env file")
        exit(1)
    
    app.run(debug=True, host='0.0.0.0', port=3000) 