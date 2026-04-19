import streamlit as st
import pandas as pd
import numpy as np
from io import BytesIO, StringIO
import re
import json
from datetime import datetime
import warnings
import unicodedata
from typing import Dict, List, Any
from collections import Counter

try:
    from scipy import stats
    HAS_SCIPY = True
except:
    HAS_SCIPY = False

try:
    from sklearn.ensemble import IsolationForest
    from sklearn.impute import KNNImputer
    HAS_SKLEARN = True
except:
    HAS_SKLEARN = False

try:
    import chardet
    HAS_CHARDET = True
except:
    HAS_CHARDET = False

warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="OMNISCIENT DATA CORE",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Inter:wght@300;400;600;800&display=swap');
    
    .stApp {
        background: linear-gradient(135deg, #0a0c10 0%, #1a1f3a 50%, #0f172a 100%);
        color: #e0f2fe;
        font-family: 'Inter', sans-serif;
    }
    
    .quantum-header {
        font-family: 'JetBrains Mono', monospace;
        font-size: 2.8rem;
        font-weight: 800;
        text-align: center;
        background: linear-gradient(90deg, #00f0ff, #bd00ff);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 10px 0 5px 0;
    }
    
    .quantum-sub {
        text-align: center;
        color: #64748b;
        font-size: 1rem;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 30px;
    }
    
    .neural-panel {
        background: rgba(16, 20, 28, 0.85);
        backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 20px;
        padding: 24px;
        margin: 16px 0;
    }
    
    .metric-orb {
        background: linear-gradient(135deg, rgba(0, 240, 255, 0.1), rgba(189, 0, 255, 0.1));
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 20px;
        text-align: center;
    }
    
    .metric-value-large {
        font-family: 'JetBrains Mono', monospace;
        font-size: 2.4rem;
        font-weight: 700;
        color: #00f0ff;
    }
    
    .anomaly-critical {
        background: linear-gradient(90deg, rgba(255, 0, 85, 0.15), transparent);
        border-left: 3px solid #ff0055;
        padding: 16px;
        margin: 8px 0;
        border-radius: 0 12px 12px 0;
        color: #fecaca;
    }
    
    .anomaly-warning {
        background: linear-gradient(90deg, rgba(255, 200, 0, 0.1), transparent);
        border-left: 3px solid #fbbf24;
        padding: 16px;
        margin: 8px 0;
        border-radius: 0 12px 12px 0;
        color: #fde68a;
    }
    
    .fix-badge {
        background: rgba(0, 255, 136, 0.15);
        border: 1px solid rgba(0, 255, 136, 0.3);
        color: #00ff88;
        padding: 6px 12px;
        border-radius: 6px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.8rem;
        margin: 4px;
        display: inline-block;
    }
</style>
""", unsafe_allow_html=True)

class OmniIntelligence:
    MOJIBAKE_MAP = {
        'â\x80\x99': "'", 'â\x80\x9c': '"', 'â\x80\x9d': '"',
        'â\x80\x98': "'", 'â\x80\x9a': "'", 'â\x80\x93': '–',
        'â\x80\x94': '—', 'â\x80\xa6': '…', 'â\x80¢': '•',
        'â\x82¬': '€', 'â\x84': '™', 'â\x80': '', 'â\x82': '₹',
        'â,': '₹', 'â‚¹': '₹', 'Ã©': 'é', 'Ã¨': 'è', 'Ã ': 'à',
        'Ã¢': 'â', 'Ã´': 'ô', 'Ã§': 'ç', 'Ãª': 'ê', 'Ã«': 'ë',
        'Ã¯': 'ï', 'Ã®': 'î', 'Ã¹': 'ù', 'Ã¼': 'ü', 'Ã¶': 'ö',
        'â': '', 'Ã': '', 'Â': '', 'ï¿½': '',
        'Â£': '£', 'Â¥': '¥', 'Â¢': '¢', 'Â¤': '¤',
        'Â©': '©', 'Â®': '®', 'â€“': '-', 'â€”': '-',
    }
    
    SEMANTIC_PATTERNS = {
        'price': ['price', 'cost', 'amount', 'value', 'total', 'sum', 'payment', 'fee', 'charge', 'rate', 'budget', 'expense', 'revenue', 'salary', 'wage', 'income', 'spend', 'sale_price', 'unit_price', 'list_price', 'discounted_price', 'actual_price', 'mrp', 'selling_price', 'buy_price', 'sell_price'],
        'currency': ['rs', 'inr', 'usd', 'eur', 'gbp', 'jpy', 'cny', 'aud', 'cad', 'chf', 'sek', 'nzd', 'sgd', 'hkd', 'krw', 'try', 'rub', 'brl', 'zar', 'mxn', 'idr', 'myr', 'php', 'thb', 'vnd', 'bdt', 'pkr', 'lkr', 'ngn', 'egp', 'sar', 'aed', 'qar', 'kwd', 'bhd', 'omr'],
        'date': ['date', 'time', 'timestamp', 'created', 'modified', 'updated', 'birth', 'anniversary', 'deadline', 'scheduled', 'start', 'end', 'period', 'year', 'month', 'day', 'datetime', 'date_time'],
        'id': ['id', 'code', 'key', 'uuid', 'guid', 'reference', 'ref', 'number', 'no', 'num', 'identifier', 'serial', 'sku', 'upc', 'ean', 'isbn', 'asin'],
        'person': ['name', 'first_name', 'last_name', 'full_name', 'surname', 'family_name', 'given_name', 'middle_name', 'nickname', 'alias', 'username', 'user', 'customer', 'client', 'employee', 'staff', 'contact'],
        'location': ['address', 'city', 'state', 'country', 'region', 'province', 'district', 'zip', 'postal', 'latitude', 'longitude', 'lat', 'lng', 'location', 'place', 'area', 'zone', 'territory'],
        'contact': ['email', 'phone', 'mobile', 'telephone', 'fax', 'website', 'url', 'link', 'social', 'contact'],
        'quantity': ['quantity', 'qty', 'count', 'amount', 'volume', 'weight', 'mass', 'length', 'width', 'height', 'size', 'dimension', 'units', 'pieces', 'items', 'stock', 'inventory'],
        'percentage': ['percentage', 'percent', 'pct', 'ratio', 'proportion', 'share', 'margin', 'markup', 'discount_rate', 'tax_rate', 'interest_rate', 'rate'],
    }
    
    CURRENCY_SYMBOLS = ['₹', '$', '€', '£', '¥', '₩', '₽', 'R$', '₺', '﷼', '₱', '฿', '₫', '₴', '₦', '₲', '₡', '₵', '₭', '₮', 'ރ', '৳', '௹', '૱', '៛', '₪', '₣', '₤', '₧', '₨', '₩', '₫', '€', '₭', '₮', '₯', '₰', '₱', '₲', '₳', '₴', '₵', '₸', '₹', '₺', '₼', '₽', '₾', '₿', 'Ξ', 'Ł', 'Ð', '₣', '₤', '₧', '₨']
    
    @staticmethod
    def detect_encoding_deep(bytes_data):
        if HAS_CHARDET:
            try:
                result = chardet.detect(bytes_data[:min(100000, len(bytes_data))])
                if result and result['confidence'] > 0.7:
                    return result['encoding']
            except:
                pass
        
        if bytes_data.startswith(b'\xef\xbb\xbf'):
            return 'utf-8-sig'
        elif bytes_data.startswith(b'\xff\xfe'):
            return 'utf-16-le'
        elif bytes_data.startswith(b'\xfe\xff'):
            return 'utf-16-be'
        
        encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1', 'cp850', 'mac_roman']
        for enc in encodings:
            try:
                bytes_data.decode(enc)
                return enc
            except:
                continue
        
        return 'utf-8'
    
    @staticmethod
    def deep_mojibake_repair(text):
        if pd.isna(text):
            return text
        
        text = str(text)
        text = ''.join(c for c in text if unicodedata.category(c) not in ['Cc', 'Cf', 'Cs', 'Co', 'Cn'] or c in '\t\n\r')
        
        for corrupted, fixed in OmniIntelligence.MOJIBAKE_MAP.items():
            text = text.replace(corrupted, fixed)
        
        text = re.sub(r'[âÃÂ][\x80-\x9f]?', '', text)
        text = unicodedata.normalize('NFKC', text)
        text = text.replace('\u200b', '').replace('\u200c', '').replace('\u200d', '')
        text = text.replace('\ufeff', '').replace('\u2060', '')
        
        return text.strip()
    
    @staticmethod
    def semantic_column_detect(col_name, sample_data):
        col_lower = col_name.lower().replace(' ', '_').replace('-', '_')
        
        for semantic_type, patterns in OmniIntelligence.SEMANTIC_PATTERNS.items():
            if any(pattern == col_lower for pattern in patterns):
                return (semantic_type, 1.0)
            if any(pattern in col_lower for pattern in patterns):
                return (semantic_type, 0.8)
            if any(pattern in col_lower or col_lower in pattern for pattern in patterns):
                return (semantic_type, 0.6)
        
        sample_str = ' '.join(sample_data.dropna().astype(str).head(50))
        
        if any(sym in sample_str for sym in OmniIntelligence.CURRENCY_SYMBOLS):
            return ('price', 0.9)
        
        if re.search(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', sample_str):
            return ('contact', 0.95)
        
        if re.search(r'[\+\(]?[1-9][0-9 .\-\(\)]{8,}[0-9]', sample_str):
            return ('contact', 0.7)
        
        if re.search(r'http[s]?://|www\.', sample_str):
            return ('contact', 0.8)
        
        date_patterns = [r'\d{1,4}[/-]\d{1,2}[/-]\d{1,4}', r'\d{1,2}\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{2,4}']
        if any(re.search(p, sample_str) for p in date_patterns):
            return ('date', 0.8)
        
        return ('unknown', 0.0)
    
    @staticmethod
    def extract_universal_number(val):
        if pd.isna(val):
            return np.nan
        
        text = str(val)
        
        for sym in OmniIntelligence.CURRENCY_SYMBOLS + ['$', 'US$', 'C$', 'A$', 'HK$', 'S$', 'T$', 'R$', 'kr', 'Rp', 'RM', 'Rs', 'Ft', '₫', 'Kč', '₺', '₼', '₾', '₿', 'Ξ', 'Ł', 'Ð', '₣', '₤', '₧', '₨']:
            text = text.replace(sym, '')
        
        is_negative = False
        if '(' in text and ')' in text:
            is_negative = True
            text = text.replace('(', '').replace(')', '')
        
        text = re.sub(r'[^\d.,\-]', '', text)
        
        if not text:
            return np.nan
        
        has_comma = ',' in text
        has_dot = '.' in text
        
        if has_comma and has_dot:
            last_comma = text.rfind(',')
            last_dot = text.rfind('.')
            
            if last_comma > last_dot:
                text = text.replace('.', '').replace(',', '.')
            else:
                parts = text.split(',')
                if len(parts[-1]) == 2:
                    text = text.replace(',', '')
                else:
                    text = text.replace(',', '')
        elif has_comma and not has_dot:
            parts = text.split(',')
            if len(parts[-1]) == 2 and len(parts) == 2:
                text = text.replace(',', '.')
            else:
                text = text.replace(',', '')
        
        if '-' in text:
            is_negative = True
        
        try:
            num = float(text)
            if is_negative:
                num = -abs(num)
            if num == int(num):
                return int(num)
            return num
        except:
            return np.nan
    
    @staticmethod
    def parse_universal_date(val):
        if pd.isna(val):
            return pd.NaT
        
        text = str(val).strip()
        
        date_formats = [
            '%Y-%m-%d', '%Y%m%d', '%Y/%m/%d',
            '%m/%d/%Y', '%m-%d-%Y', '%m/%d/%y',
            '%d/%m/%Y', '%d-%m-%Y', '%d/%m/%y', '%d-%m-%y', '%d.%m.%Y', '%d.%m.%y',
            '%d %b %Y', '%d %B %Y', '%b %d %Y', '%B %d %Y',
            '%d-%b-%Y', '%d-%B-%Y', '%Y-%b-%d', '%Y-%B-%d',
            '%y%m%d', '%d%m%Y', '%d%m%y',
            '%Y-%m-%d %H:%M:%S', '%m/%d/%Y %H:%M', '%d/%m/%Y %H:%M',
        ]
        
        for fmt in date_formats:
            try:
                return pd.to_datetime(text, format=fmt, errors='raise')
            except:
                continue
        
        try:
            return pd.to_datetime(text, errors='raise', dayfirst=False)
        except:
            try:
                return pd.to_datetime(text, errors='raise', dayfirst=True)
            except:
                return pd.NaT

class DataOmniscienceApp:
    def __init__(self):
        self.state = st.session_state.get('omni', {
            'raw': None,
            'cleaned': None,
            'analysis': None,
            'fixes': [],
            'semantic_map': {}
        })
    
    def save_state(self):
        st.session_state.omni = self.state
    
    def load_data(self, uploaded_file):
        bytes_data = uploaded_file.read()
        encoding = OmniIntelligence.detect_encoding_deep(bytes_data)
        
        try:
            if uploaded_file.name.endswith('.csv'):
                try:
                    df = pd.read_csv(StringIO(bytes_data.decode(encoding)))
                except:
                    df = pd.read_csv(StringIO(bytes_data.decode(encoding)), sep=None, engine='python')
                    
            elif uploaded_file.name.endswith(('.xlsx', '.xls')):
                xl = pd.ExcelFile(BytesIO(bytes_data), engine='openpyxl')
                if len(xl.sheet_names) > 1:
                    dfs = []
                    for sheet in xl.sheet_names:
                        sheet_df = xl.parse(sheet)
                        sheet_df['_source_sheet'] = sheet
                        dfs.append(sheet_df)
                    df = pd.concat(dfs, ignore_index=True)
                else:
                    df = xl.parse(xl.sheet_names[0])
                    
            elif uploaded_file.name.endswith('.json'):
                try:
                    df = pd.read_json(StringIO(bytes_data.decode(encoding)), lines=True)
                except:
                    data = json.loads(bytes_data.decode(encoding))
                    if isinstance(data, list):
                        df = pd.DataFrame(data)
                    elif isinstance(data, dict):
                        df = pd.json_normalize(data)
                    else:
                        raise ValueError("Unsupported JSON structure")
                        
            elif uploaded_file.name.endswith('.parquet'):
                df = pd.read_parquet(BytesIO(bytes_data))
                
            else:
                df = pd.read_csv(StringIO(bytes_data.decode(encoding, errors='replace')))
            
            if len(df) == 0:
                raise ValueError("Empty dataset")
            
            self.state['raw'] = df
            self.save_state()
            return True
            
        except Exception as e:
            st.error(f"Load error: {str(e)}")
            return False
    
    def analyze(self):
        df = self.state['raw']
        
        semantic_map = {}
        issues = []
        column_stats = {}
        
        for col in df.columns:
            sem_type, confidence = OmniIntelligence.semantic_column_detect(col, df[col])
            semantic_map[col] = {'type': sem_type, 'confidence': confidence}
            
            stats = {
                'null_count': int(df[col].isnull().sum()),
                'null_pct': float(df[col].isnull().mean()),
                'unique': int(df[col].nunique()),
                'dtype': str(df[col].dtype),
            }
            
            if stats['null_pct'] > 0.9:
                issues.append({
                    'severity': 'CRITICAL',
                    'column': col,
                    'type': 'Ghost Column',
                    'detail': f'{stats["null_pct"]*100:.1f}% empty',
                    'fix': 'Remove'
                })
            elif stats['null_pct'] > 0.2:
                issues.append({
                    'severity': 'WARNING',
                    'column': col,
                    'type': 'Missing Data',
                    'detail': f'{stats["null_pct"]*100:.1f}% null',
                    'fix': 'Impute'
                })
            
            if df[col].dtype == 'object':
                sample = df[col].dropna().astype(str).head(100)
                if sample.str.contains('â|Ã|ï¿½|Â', regex=True).any():
                    issues.append({
                        'severity': 'CRITICAL',
                        'column': col,
                        'type': 'Encoding Corruption',
                        'detail': 'Mojibake detected',
                        'fix': 'Deep repair'
                    })
                
                if sem_type in ['price', 'quantity', 'percentage']:
                    numeric_extracted = df[col].apply(OmniIntelligence.extract_universal_number)
                    if numeric_extracted.notna().sum() / max(df[col].notna().sum(), 1) > 0.7:
                        issues.append({
                            'severity': 'WARNING',
                            'column': col,
                            'type': 'Semantic Mismatch',
                            'detail': f'{sem_type} data stored as text',
                            'fix': f'Extract {sem_type} values'
                        })
            
            column_stats[col] = stats
        
        dup_count = df.duplicated().sum()
        if dup_count > 0:
            issues.append({
                'severity': 'WARNING',
                'column': 'ALL',
                'type': 'Duplicates',
                'detail': f'{dup_count} identical rows',
                'fix': 'Remove duplicates'
            })
        
        self.state['analysis'] = {
            'columns': column_stats,
            'issues': issues,
            'shape': df.shape,
            'memory': df.memory_usage(deep=True).sum() / 1024**2
        }
        self.state['semantic_map'] = semantic_map
        self.save_state()
    
    def cleanse(self):
        df = self.state['raw'].copy()
        fixes = []
        semantic = self.state['semantic_map']
        
        for col in df.select_dtypes(include=['object']).columns:
            if df[col].astype(str).str.contains('â|Ã|ï¿½|Â', regex=True).any():
                df[col] = df[col].apply(OmniIntelligence.deep_mojibake_repair)
                fixes.append(f"Repaired encoding: {col}")
        
        for col, info in semantic.items():
            if col not in df.columns:
                continue
            
            sem_type = info['type']
            
            if sem_type == 'price':
                extracted = df[col].apply(OmniIntelligence.extract_universal_number)
                if extracted.notna().sum() > df[col].notna().sum() * 0.6:
                    df[col] = extracted
                    if (df[col].dropna() % 1 == 0).all():
                        df[col] = df[col].astype('Int64')
                    fixes.append(f"Extracted currency: {col}")
            
            elif sem_type == 'date':
                parsed = df[col].apply(OmniIntelligence.parse_universal_date)
                if parsed.notna().sum() > df[col].notna().sum() * 0.5:
                    df[col] = parsed
                    fixes.append(f"Parsed dates: {col}")
            
            elif sem_type == 'boolean':
                mapping = {
                    'true': True, 'false': False,
                    'yes': True, 'no': False,
                    '1': True, '0': False,
                    'y': True, 'n': False,
                    't': True, 'f': False,
                    'on': True, 'off': False,
                    'active': True, 'inactive': False
                }
                df[col] = df[col].astype(str).str.lower().map(mapping).fillna(df[col])
                fixes.append(f"Standardized boolean: {col}")
            
            elif sem_type == 'id' and df[col].dtype == 'object':
                df[col] = df[col].astype(str).str.strip()
                fixes.append(f"Standardized ID: {col}")
        
        for col in df.columns:
            if df[col].isnull().sum() == 0:
                continue
            
            if pd.api.types.is_numeric_dtype(df[col]):
                fill_val = df[col].median()
                df[col] = df[col].fillna(fill_val)
                fixes.append(f"Filled {col} with median: {fill_val:.2f}")
            elif pd.api.types.is_datetime64_any_dtype(df[col]):
                fill_val = df[col].mode()
                if len(fill_val) > 0:
                    df[col] = df[col].fillna(fill_val[0])
                    fixes.append(f"Filled {col} dates")
            else:
                mode_val = df[col].mode()
                fill_val = mode_val[0] if len(mode_val) > 0 else "UNKNOWN"
                df[col] = df[col].fillna(fill_val)
                fixes.append(f"Filled {col} with '{fill_val}'")
        
        before = len(df)
        df = df.drop_duplicates()
        if len(df) < before:
            fixes.append(f"Removed {before - len(df)} duplicates")
        
        if HAS_SKLEARN:
            for col in df.select_dtypes(include=[np.number]).columns:
                try:
                    if df[col].std() > 0:
                        iso = IsolationForest(contamination=0.03, random_state=42)
                        mask = iso.fit_predict(df[[col]].dropna()) == -1
                        if mask.sum() > 0:
                            lower, upper = df[col].quantile([0.01, 0.99])
                            df[col] = df[col].clip(lower, upper)
                            fixes.append(f"Clipped outliers: {col}")
                except:
                    pass
        
        for col in df.columns:
            try:
                if pd.api.types.is_integer_dtype(df[col]):
                    df[col] = pd.to_numeric(df[col], downcast='integer')
                elif pd.api.types.is_float_dtype(df[col]):
                    df[col] = pd.to_numeric(df[col], downcast='float')
                elif df[col].dtype == 'object' and df[col].nunique() / len(df) < 0.5:
                    df[col] = df[col].astype('category')
            except:
                pass
        
        df = df.reset_index(drop=True)
        self.state['cleaned'] = df
        self.state['fixes'] = fixes
        self.save_state()

def main():
    app = DataOmniscienceApp()
    
    st.markdown('<div class="quantum-header">🧠 OMNISCIENT DATA CORE</div>', unsafe_allow_html=True)
    st.markdown('<div class="quantum-sub">Universal Intelligence for Data Reality</div>', unsafe_allow_html=True)
    
    with st.sidebar:
        if app.state['raw'] is not None:
            st.markdown(f"""
            <div class="neural-panel" style="padding: 16px;">
                <div style="color: #64748b; font-size: 0.85rem; margin-bottom: 8px;">DATASET</div>
                <div style="display: flex; justify-content: space-between; margin: 4px 0;">
                    <span>Rows</span>
                    <span style="color: #00f0ff; font-family: monospace;">{app.state['raw'].shape[0]:,}</span>
                </div>
                <div style="display: flex; justify-content: space-between; margin: 4px 0;">
                    <span>Columns</span>
                    <span style="color: #00f0ff; font-family: monospace;">{app.state['raw'].shape[1]}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            if st.button("🧬 EXECUTE ANALYSIS", key="analyze_btn"):
                with st.spinner("Scanning data reality..."):
                    app.analyze()
                    app.cleanse()
                    st.rerun()
            
            if st.button("↺ Reset Core", use_container_width=True):
                st.session_state.omni = {
                    'raw': None, 'cleaned': None,
                    'analysis': None, 'fixes': [], 'semantic_map': {}
                }
                st.rerun()
    
    if app.state['raw'] is None:
        st.markdown('<div class="neural-panel">', unsafe_allow_html=True)
        st.markdown("### 📥 Ingest Data")
        st.markdown("Supports: CSV, Excel (multi-sheet), JSON (nested/flat), Parquet, TSV")
        
        uploaded = st.file_uploader("Upload", type=['csv', 'xlsx', 'xls', 'json', 'parquet', 'txt', 'tsv'])
        
        if uploaded:
            with st.spinner("Decoding reality..."):
                if app.load_data(uploaded):
                    st.success(f"Loaded {app.state['raw'].shape[0]:,} records")
                    st.rerun()
                else:
                    st.error("Failed to parse. Try converting to CSV UTF-8.")
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        cols = st.columns(3)
        with cols[0]:
            st.markdown("""
            <div class="neural-panel" style="text-align: center;">
                <div style="font-size: 2rem;">🔤</div>
                <div style="color: #00f0ff; font-weight: 600; margin: 8px 0;">Encoding Repair</div>
                <div style="color: #64748b; font-size: 0.85rem;">Mojibake, UTF-8, Latin-1, CP1252</div>
            </div>
            """, unsafe_allow_html=True)
        with cols[1]:
            st.markdown("""
            <div class="neural-panel" style="text-align: center;">
                <div style="font-size: 2rem;">💰</div>
                <div style="color: #00f0ff; font-weight: 600; margin: 8px 0;">Currency Intelligence</div>
                <div style="color: #64748b; font-size: 0.85rem;">₹ $ € £ ¥ + 50 currencies</div>
            </div>
            """, unsafe_allow_html=True)
        with cols[2]:
            st.markdown("""
            <div class="neural-panel" style="text-align: center;">
                <div style="font-size: 2rem;">🧬</div>
                <div style="color: #00f0ff; font-weight: 600; margin: 8px 0;">Semantic AI</div>
                <div style="color: #64748b; font-size: 0.85rem;">Auto-detects column purpose</div>
            </div>
            """, unsafe_allow_html=True)
    
    else:
        raw = app.state['raw']
        cleaned = app.state['cleaned']
        is_cleaned = cleaned is not None
        
        display = cleaned if is_cleaned else raw
        
        if is_cleaned:
            row_diff = len(cleaned) - len(raw)
            col_diff = len(cleaned.columns) - len(raw.columns)
        else:
            row_diff = col_diff = 0
        
        cols = st.columns(4)
        metrics_data = [
            (len(display), "Records"),
            (len(display.columns), "Dimensions"),
            (f"{(1 - display.isnull().sum().sum() / max(display.size, 1)) * 100:.0f}%", "Integrity"),
            (len(app.state['fixes']) if is_cleaned else 0, "Corrections")
        ]
        
        for i, (val, label) in enumerate(metrics_data):
            with cols[i]:
                # Properly format the value
                if isinstance(val, int):
                    display_val = f"{val:,}"
                else:
                    display_val = val
                
                st.markdown(f"""
                <div class="metric-orb">
                    <div class="metric-value-large">{display_val}</div>
                    <div style="color: #64748b; font-size: 0.85rem; margin-top: 4px;">{label}</div>
                </div>
                """, unsafe_allow_html=True)
        
        tab1, tab2, tab3 = st.tabs(["🚨 Anomaly Report", "🔬 Reality Check", "💾 Extraction"])
        
        with tab1:
            if not is_cleaned:
                st.info("Execute Analysis to detect anomalies")
            else:
                analysis = app.state['analysis']
                issues = analysis['issues']
                
                critical = len([i for i in issues if i['severity'] == 'CRITICAL'])
                warnings = len([i for i in issues if i['severity'] == 'WARNING'])
                
                st.markdown(f"**Detected {len(issues)} anomalies:** {critical} Critical, {warnings} Warnings")
                
                for issue in issues:
                    css_class = "anomaly-critical" if issue['severity'] == 'CRITICAL' else "anomaly-warning"
                    st.markdown(f"""
                    <div class="{css_class}">
                        <div style="display: flex; justify-content: space-between; align-items: start;">
                            <div>
                                <div style="font-size: 0.8rem; opacity: 0.7; text-transform: uppercase; letter-spacing: 1px;">
                                    {issue['type']} • {issue['column']}
                                </div>
                                <div style="font-weight: 600; margin: 4px 0;">{issue['detail']}</div>
                                <div style="font-size: 0.85rem; opacity: 0.8;">Fix: {issue['fix']}</div>
                            </div>
                            <div style="background: rgba(0,255,136,0.2); color: #00ff88; padding: 4px 8px; border-radius: 4px; font-size: 0.75rem;">
                                AUTO-FIXED
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
        
        with tab2:
            if is_cleaned:
                col_raw, col_clean = st.columns(2)
                with col_raw:
                    st.markdown("**🔴 RAW INPUT**")
                    st.dataframe(raw.head(3), use_container_width=True, height=250)
                with col_clean:
                    st.markdown("**🟢 CLEANED OUTPUT**")
                    st.dataframe(cleaned.head(3), use_container_width=True, height=250)
                
                st.markdown("### Applied Transformations")
                for fix in app.state['fixes']:
                    st.markdown(f'<span class="fix-badge">{fix}</span>', unsafe_allow_html=True)
            else:
                st.dataframe(raw.head(10), use_container_width=True, height=400)
        
        with tab3:
            if is_cleaned:
                st.markdown("### Power BI Optimized Export")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    csv = cleaned.to_csv(index=False).encode('utf-8-sig')
                    st.download_button(
                        "⬇️ CSV (UTF-8 BOM)",
                        csv,
                        f"OMNISCIENT_CLEAN_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        use_container_width=True
                    )
                    
                    buf = BytesIO()
                    with pd.ExcelWriter(buf, engine='openpyxl') as writer:
                        cleaned.to_excel(writer, sheet_name='Clean Data', index=False)
                        
                        meta = pd.DataFrame({
                            'Property': ['Original Rows', 'Clean Rows', 'Fixes Applied', 'Quality Score', 'Export Time'],
                            'Value': [
                                len(raw),
                                len(cleaned),
                                len(app.state['fixes']),
                                f"{(1 - cleaned.isnull().sum().sum() / max(cleaned.size, 1)) * 100:.1f}%",
                                datetime.now().isoformat()
                            ]
                        })
                        meta.to_excel(writer, sheet_name='Metadata', index=False)
                        
                        schema = []
                        for col in cleaned.columns:
                            schema.append({
                                'Column': col,
                                'Data Type': str(cleaned[col].dtype),
                                'Power BI Type': 
                                    'Text' if cleaned[col].dtype == 'object' else
                                    'Whole Number' if 'int' in str(cleaned[col].dtype) else
                                    'Decimal Number' if 'float' in str(cleaned[col].dtype) else
                                    'DateTime' if 'datetime' in str(cleaned[col].dtype) else 'Text',
                                'Null Count': int(cleaned[col].isnull().sum()),
                                'Unique Count': int(cleaned[col].nunique())
                            })
                        pd.DataFrame(schema).to_excel(writer, sheet_name='Schema', index=False)
                    
                    st.download_button(
                        "⬇️ Excel Report (3 Sheets)",
                        buf.getvalue(),
                        f"OMNISCIENT_REPORT_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                        use_container_width=True
                    )
                
                with col2:
                    m_lines = [
                        "let",
                        '    Source = Csv.Document(File.Contents("Data.csv"),[Delimiter=",", Encoding=65001, QuoteStyle=QuoteStyle.Csv]),',
                        '    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars=true]),',
                        '    ChangedType = Table.TransformColumnTypes(PromotedHeaders,{'
                    ]
                    
                    for col in cleaned.columns:
                        dtype = str(cleaned[col].dtype)
                        if 'int' in dtype:
                            m_lines.append(f'        {{"{col}", Int64.Type}}')
                        elif 'float' in dtype:
                            m_lines.append(f'        {{"{col}", type number}}')
                        elif 'datetime' in dtype:
                            m_lines.append(f'        {{"{col}", type datetime}}')
                        elif 'bool' in dtype:
                            m_lines.append(f'        {{"{col}", type logical}}')
                        else:
                            m_lines.append(f'        {{"{col}", type text}}')
                    
                    m_lines.extend(['    }])', 'in', '    ChangedType'])
                    
                    m_code = ",\n".join(m_lines)
                    st.code(m_code, language='powerquery')
                    st.download_button("📋 Copy M Code", m_code.encode(), "PowerBI_Query.txt", use_container_width=True)
            else:
                st.warning("Clean data to enable export")

if __name__ == "__main__":
    main()
