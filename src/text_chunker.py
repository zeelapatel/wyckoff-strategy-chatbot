"""Text chunking utilities for document processing"""


class TextChunker:
    """Chunk documents for better retrieval"""
    
    def __init__(self, chunk_size=500, chunk_overlap=50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def chunk_text(self, text, metadata=None):
        """Split text into chunks"""
        if not text or not text.strip():
            return []
        
        # Simple chunking by character count (can be improved with sentence splitting)
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = start + self.chunk_size
            chunk = text[start:end]
            
            # Try to break at sentence boundary
            if end < text_length:
                last_period = chunk.rfind('.')
                last_newline = chunk.rfind('\n')
                break_point = max(last_period, last_newline)
                if break_point > self.chunk_size * 0.5:  # Only if we're not too far back
                    chunk = text[start:start + break_point + 1]
                    end = start + break_point + 1
            
            if chunk.strip():
                chunk_metadata = metadata.copy() if metadata else {}
                chunk_metadata['chunk_index'] = len(chunks)
                chunks.append({
                    'text': chunk.strip(),
                    'metadata': chunk_metadata
                })
            
            start = end - self.chunk_overlap
        
        return chunks

