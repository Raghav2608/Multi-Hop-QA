"""Transactional per-question checkpoints, separate from final result exports."""
import hashlib
import json
import sqlite3
from dataclasses import asdict
from pathlib import Path


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


class Checkpoint:
    def __init__(self, out_dir, examples, config, resume):
        self.path = Path(out_dir) / 'checkpoint.sqlite3'
        self.resume = resume
        ids = [e.id for e in examples]
        if len(ids) != len(set(ids)):
            raise ValueError('Duplicate question IDs')
        digest = hashlib.sha256()
        for example in examples:
            digest.update(canonical(asdict(example)).encode('utf-8') + b'\n')
        stable = dict(config)
        stable['provenance'] = {k: v for k, v in config['provenance'].items()
                                if k not in ('time_utc', 'platform')}
        self.signature = canonical({'version': 1, 'examples': digest.hexdigest(), 'config': stable})

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.resume and not self.path.exists():
            raise ValueError('No checkpoint to resume; start without --resume')
        if not self.resume and (self.path.exists() or (self.path.parent / 'records.jsonl').exists()):
            raise ValueError('Output already exists; use --resume or a new output directory')
        self.db = sqlite3.connect(self.path, timeout=5)
        try:
            self.db.execute('PRAGMA synchronous=FULL')
            self.db.execute('CREATE TABLE IF NOT EXISTS manifest (signature TEXT NOT NULL)')
            self.db.execute('CREATE TABLE IF NOT EXISTS records (id TEXT PRIMARY KEY, payload TEXT NOT NULL)')
            row = self.db.execute('SELECT signature FROM manifest').fetchone()
            if row is None:
                self.db.execute('INSERT INTO manifest VALUES (?)', (self.signature,))
                self.db.commit()
            elif row[0] != self.signature:
                raise ValueError('Checkpoint configuration or dataset differs; use original settings or a new output directory')
            return self
        except BaseException:
            self.db.close()
            raise

    def __exit__(self, *args):
        self.db.close()

    def get(self, question_id):
        from evaluation.base_evaluator import EvalRecord
        from retriever.base_retriever import Document, RetrievalResult
        row = self.db.execute('SELECT payload FROM records WHERE id=?', (question_id,)).fetchone()
        if row is None:
            return None
        data = json.loads(row[0])
        data['example_id'] = data.pop('id')
        data['retrieved'] = [RetrievalResult(Document(d['document_id'], d['text'],
                            {'title': d['title'], 'url': d['url']}), d['score']) for d in data['retrieved']]
        return EvalRecord(**data)

    def put(self, record, payload):
        with self.db:
            self.db.execute('INSERT OR REPLACE INTO records VALUES (?, ?)',
                            (record.example_id, canonical(payload)))
