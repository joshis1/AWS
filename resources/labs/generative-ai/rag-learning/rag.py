import math
import heapq
from collections.abc import Iterable

documents = [
    {
        'id': 'D001',
        'title': "Claim Assessment",
        'content': "Supporting documents must be uploaded before assessment begins.",
        'version': 1,
        'access': "Public"
    },
    {
        'id': 'D002',
        'title': "Notification Failure",
        'content': "Failed notifications enter a retry queue. Operations is alerted after three failed attempts.",
        'version': 2,
        'access': "Internal"
    },
    {
        'id': 'D003',
        'title': "Payment Status",
        'content': "Customers can check payment status through the claims portal.",
        'version': 1,
        'access': "Public"
    }
]
	   
def get_document_by_id(documents, document_id) -> dict | None:
    for document in documents:
        if document['id'] == document_id:
            return document
    return None

def get_public_documents(documents) -> list:
    docs = []
    for document in documents:
        if document['access'] == 'Public':
            docs.append(document)
    return docs

def build_document_index(documents: list) -> dict:
    doc_dict = {}
    for document in documents:
        doc_id = document['id']
        doc_dict[doc_id] = document
    return doc_dict

def chunk_document(content: str, chunk_size: int) -> list[str]:
    chunk_list = []
    temp_list = []
    if chunk_size <= 0:
        return chunk_list
    for word in content.split():
        temp_list.append(word)
        if len(temp_list) == chunk_size:
            chunk_list.append(" ".join(temp_list))
            temp_list.clear()
    if len(temp_list):
        chunk_list.append(" ".join(temp_list))
    return chunk_list



'''
Time complexity: O(n)
Space complexity: 0(1)

'''
def cosine_similarity(vector_a: list[float], vector_b: list[float]) -> float:
    if len(vector_a) != len(vector_b):
        raise ValueError('Vector must have equal dimensions')
    dot_num = 0.0
    vector_a_mag_square = 0.0
    vector_b_mag_square = 0.0
    for num_vec_a, num_vec_b in zip(vector_a, vector_b):
        dot_num = num_vec_a * num_vec_b + dot_num
        vector_a_mag_square = num_vec_a * num_vec_a + vector_a_mag_square
        vector_b_mag_square = num_vec_b * num_vec_b + vector_b_mag_square
    if vector_a_mag_square == 0 or vector_b_mag_square == 0:
        raise ValueError("Invalid Vector")
    return dot_num/(math.sqrt(vector_a_mag_square) * math.sqrt(vector_b_mag_square))

def get_top_k(scores: Iterable[tuple[str,float]], k: int) ->list:
    min_heap = []
    if k <= 0:
        return min_heap
    for document_id, score in scores:
        if len(min_heap) < k: # build the heapq 
            heapq.heappush(min_heap, (score,document_id))
        else:
            if min_heap[0][0] < score:
                heapq.heapreplace(min_heap,(score,document_id))
    return sorted(min_heap, reverse=True)

def generate_similarity_scores(query_embedding: list[float], document_embeddings: dict[str, list[float]]):
    for doc_id, doc_score_vector in document_embeddings.items():
        yield (doc_id, cosine_similarity(query_embedding, doc_score_vector))


def assemble_context(top_k_list: list[tuple[float, str]], document_index: dict) -> str:
    llm_list = []
    for _, doc_id in top_k_list:
        llm_list.append(document_index[doc_id]['content'])
    return ("\n\n").join(llm_list)


def retrieve_context(
    query_embedding: list[float],
    document_embeddings: dict[str, list[float]],
    doc_index: dict,
    k: int
) -> str:
    # 1. Obtain the similarity scores generator
    score_gen = generate_similarity_scores(query_embedding, document_embeddings)

    # 2. Retrieve top k documents
    top_context_list = get_top_k(score_gen, k)

    # 3. Return the assembled context
    return assemble_context(top_context_list, doc_index)



if __name__ == "__main__":
    print(documents)
    print(get_document_by_id(documents, "D002"))
    print(get_document_by_id(documents, "D999"))
    print(build_document_index(documents))
    print(get_public_documents(documents))
    content = "Insurance claims require supporting medical evidence before assessment can begin."
    print(chunk_document(content, 2))
    try:
        print(cosine_similarity([1, 2], [3, 4]))
    except ValueError as e:
         print(f"Invalid input: {e}")
    except Exception as e:
         print(f"Invalid: {e}")

    scores = {
    "D001": 0.95,
    "D002": 0.32,
    "D003": 0.87,
    "D004": 0.12,
    "D005": 0.78
    }
    # print(get_top_k(scores,3))
    query_embedding = [1.0, 0.0, 0.0]
    document_embeddings = {
    "D001": [0.8, 0.2, 0.0],
    "D002": [0.0, 1.0, 0.0],
    "D003": [0.9, 0.1, 0.0]
    }
    scores = generate_similarity_scores(query_embedding, document_embeddings)
    top_k_list = get_top_k(scores, 2)
    #print(top_k_list)
    doc_index = build_document_index(documents)
    print(assemble_context(top_k_list, doc_index))
    print('Testing..retrieve context')
    context = retrieve_context(query_embedding, document_embeddings,doc_index, 3 )
    print(context)
   




    


