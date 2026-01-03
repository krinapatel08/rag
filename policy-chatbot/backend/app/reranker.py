from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore, QueryBundle
from typing import List, Optional

class CustomReranker(BaseNodePostprocessor):
    def _postprocess_nodes(
        self, nodes: List[NodeWithScore], query_bundle: Optional[QueryBundle] = None
    ) -> List[NodeWithScore]:
        
        W1, W2, W3, W4 = 0.5, 0.2, 0.2, 0.1
        reranked_nodes = []
        
        for node_with_score in nodes:
            score = node_with_score.score 
            metadata = node_with_score.node.metadata
            text_content = node_with_score.node.get_content().lower()

            # 1. Recency Boost (W2)
            recency_score = 1.0 if any(y in str(metadata) for y in ["2024", "2025", "2026"]) else 0.5
            
            # 2. Hierarchy Bonus (W3) - Fuzzy matching for scanned text
            keywords = ["defin", "overv", "guideline", "shift", "core", "policy"]
            hierarchy_score = 1.0 if any(word in text_content for word in keywords) else 0.0
            
            # 3. Adjacent Chunk (W4)
            has_neighbors = 1.0 if node_with_score.node.relationships else 0.0

            # Task 3 Requirement: The Scoring Function
            final_score = (score * W1) + (recency_score * W2) + (hierarchy_score * W3) + (has_neighbors * W4)
            
            node_with_score.score = final_score
            reranked_nodes.append(node_with_score)

        return sorted(reranked_nodes, key=lambda x: x.score, reverse=True)