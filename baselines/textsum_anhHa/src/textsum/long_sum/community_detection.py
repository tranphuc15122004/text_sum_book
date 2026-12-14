from pprint import pprint
from typing import List, Set
import pymupdf
import numpy as np
import nltk
#nltk.download('punkt_tab')
import underthesea
import networkx as nx
import igraph as ig
import leidenalg
import time
from ..long_sum.util import batch_segments
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..long_sum.score import link_score
import os
os.environ['TRANSFORMERS_NO_ADVISORY_WARNINGS'] = 'true'

from FlagEmbedding import BGEM3FlagModel
model = BGEM3FlagModel('/workspace/storage-shared/nlp/dungdx4/BERT/bge-m3', use_fp16=False, device='cuda:0')
from ..long_sum.llm import summarize

def distance_score(i, j, N):
    distance = abs(j - i)
    return 1 - distance/(N - 1)


def count_singleton(communities:List[Set]) -> int:
    return len([c for c in communities if len(c) == 1])

def max_com_size(communities:List[Set]) -> int:
    return max([len(c) for c in communities])

def communities_to_boundaries(communities:List[List[str]]) -> List[int]:
    # Tạo mapping sentence -> community
    sentence_to_community = {}
    for idx, comm in enumerate(communities):
        for sent in comm:
            sentence_to_community[sent] = idx
    #pprint(sentence_to_community)
    # Xác định các boundary là các chỗ chuyển community
    boundaries = []
    n = len(sentence_to_community)
    for i in range(n - 1):
        if sentence_to_community[i] != sentence_to_community[i + 1]:
            boundaries.append(i)

    return boundaries

def split_sentences_by_boundary(sentences: List[str], boundaries:List[int]) -> List[List[str]]:
    parts = []
    start = 0
    for b in boundaries:
        parts.append(sentences[start:b+1]) # b + 1 để bao gồm cả câu ở boundary
        start = b + 1

    # Phần còn lại đến hết
    if start < len(sentences):
        parts.append(sentences[start:])

    return parts

def split_sentences_by_boundary_idx_only(num_of_sentence:int, boundaries:List[int]) -> List[List[str]]:
    parts = []
    start = 0
    for b in boundaries:
        parts.append(list(range(start,b+1))) # b + 1 để bao gồm cả câu ở boundary
        start = b + 1

    # Phần còn lại đến hết
    if start < num_of_sentence:
        parts.append(list(range(start, num_of_sentence)))

    return parts

def communities_to_segments(communities:List[List[str]], sentences) -> List[List[str]]:
    return split_sentences_by_boundary(sentences, communities_to_boundaries(communities))

def communities_to_segments_idx_only(communities:List[List[str]], num_of_sentence) -> List[List[str]]:
    # Khi nào mà chưa cần lấy sentence ngay mà còn cần xử lý tiếp thì gọi hàm này
    return split_sentences_by_boundary_idx_only(num_of_sentence, communities_to_boundaries(communities))

def split(sentences: List[str], threshold=0.7, algorithm='leiden-modularity', percentage=20) -> List[List[str]]:
    start = time.time()
    n = len(sentences)
    G = nx.Graph() # nên để undirected graph
    G.add_nodes_from(range(n))

    #vectorizer = TfidfVectorizer()
    #tfidf = vectorizer.fit_transform(sentences)
    #similarity = cosine_similarity(tfidf)
    embeddings = model.encode(sentences, return_dense=True)['dense_vecs']
    similarity = cosine_similarity(embeddings)

    rel_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(1 + 1, n):
            rel_matrix[i][j] = link_score(i, j, similarity)
    mean_rel = float(np.mean(rel_matrix))
    print('Avg rel', mean_rel)
    for i in range(n):
        for j in range(i + 1, n):
            if rel_matrix[i][j] > max(threshold, mean_rel): # Để max để liên kết chuẩn hơn, vì nếu liên kết không chuẩn thì sẽ không tách được ra các com
                G.add_edge(i, j ,weight=rel_matrix[i][j])

    end = time.time()
    print('Build graph time:', end - start)
    start = time.time()
    if algorithm == 'louvain':
        communities = nx.community.louvain_communities(G, weight='weight', seed=42)
    elif algorithm == 'leiden-modularity':
        igraph_g = ig.Graph.TupleList(G.edges(), directed=False)
        partition = leidenalg.find_partition(igraph_g, leidenalg.ModularityVertexPartition, seed=42)
        communities = [list(community) for community in partition]
    elif algorithm == 'leiden-significance':
        igraph_g = ig.Graph.TupleList(G.edges(), directed=False)
        partition = leidenalg.find_partition(igraph_g, leidenalg.SignificanceVertexPartition, seed=42)
        communities = [list(community) for community in partition]
    elif algorithm == 'leiden-surprise':
        igraph_g = ig.Graph.TupleList(G.edges(), directed=False)
        partition = leidenalg.find_partition(igraph_g, leidenalg.SurpriseVertexPartition, seed=42)
        communities = [list(community) for community in partition]

    else:
        raise ValueError('Unknown algorithm')
    end = time.time()
    print(f"Community detection time: {end - start}")
    # print('Num of com:', len(communities))
    # print('Max com size:', max_com_size(communities))
    # print(f'Num of singleton: {count_singleton(communities)}')

    #result = [[sentences[i]  for i in sorted(c)] for c in communities ]
    communities = [sorted(c) for c in communities ]
    segments = communities_to_segments_idx_only(communities, n)

    # Refine lại luôn
    # Refine tạm thế này
    segments = [segment for segment in segments if len(segment) > 1]


    # Xử lý từng subgraph
    segments2 = []
    for segment in segments:
        sub_G = G.subgraph(segment)

        ranks = nx.pagerank(sub_G, weight='weight') # cái này là 1 dict
        # MMR
        lam = 1
        sorted_ranks = sorted(ranks.items(), key=lambda x: x[1], reverse=True) # đến đây có các cặp giá trị
        selected_idx = []
        for scr in sorted_ranks:
            idx = scr[0]
            if not selected_idx:
                selected_idx.append(idx)
            else:
                diversity  = similarity[idx, selected_idx].max()
                mmr_score = lam * ranks[idx] - (1 - lam) * diversity
                if mmr_score > 0.0:
                    selected_idx.append(idx)
        selected_idx.sort()
        top_n = int(len(sub_G) * percentage // 100)  # Chú ý là phải tính lại cái này với mỗi subgraph
        top_sentences = sorted([sentences[i] for i in selected_idx], key=lambda x: sentences.index(x))[:top_n]
        segments2.append(top_sentences)
    return segments2

def split2(sentences: List[str], threshold=0.7, algorithm='leiden-modularity', percentage=75) -> List[List[str]]:
    start = time.time()
    n = len(sentences)
    G = nx.Graph() # nên để undirected graph
    G.add_nodes_from(range(n))

    #vectorizer = TfidfVectorizer()
    #tfidf = vectorizer.fit_transform(sentences)
    #similarity = cosine_similarity(tfidf)
    embeddings = model.encode(sentences, return_dense=True)['dense_vecs']
    similarity = cosine_similarity(embeddings)

    rel_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(1 + 1, n):
            rel_matrix[i][j] = link_score(i, j, similarity)
    mean_rel = float(np.mean(rel_matrix))
    print('Avg rel', mean_rel)
    for i in range(n):
        for j in range(i + 1, n):
            if rel_matrix[i][j] > max(threshold, mean_rel): # Để max để liên kết chuẩn hơn, vì nếu liên kết không chuẩn thì sẽ không tách được ra các com
                G.add_edge(i, j ,weight=rel_matrix[i][j])

    end = time.time()
    print('Build graph time:', end - start)
    start = time.time()
    if algorithm == 'louvain':
        communities = nx.community.louvain_communities(G, weight='weight', seed=42)
    elif algorithm == 'leiden-modularity':
        igraph_g = ig.Graph.TupleList(G.edges(), directed=False)
        partition = leidenalg.find_partition(igraph_g, leidenalg.ModularityVertexPartition, seed=42)
        communities = [list(community) for community in partition]
    elif algorithm == 'leiden-significance':
        igraph_g = ig.Graph.TupleList(G.edges(), directed=False)
        partition = leidenalg.find_partition(igraph_g, leidenalg.SignificanceVertexPartition, seed=42)
        communities = [list(community) for community in partition]
    elif algorithm == 'leiden-surprise':
        igraph_g = ig.Graph.TupleList(G.edges(), directed=False)
        partition = leidenalg.find_partition(igraph_g, leidenalg.SurpriseVertexPartition, seed=42)
        communities = [list(community) for community in partition]

    else:
        raise ValueError('Unknown algorithm')
    end = time.time()
    print(f"Community detection time: {end - start}")
    print('Num of com:', len(communities))
    print('Max com size:', max_com_size(communities))
    print(f'Num of singleton: {count_singleton(communities)}')
    #communities = sorted(communities, key=lambda x: x[0])  # Sắp xếp lại
    communities = sorted(communities, key=lambda x: len(x), reverse=True) # Sắp xếp cụm to trước
    result = [[sentences[i]  for i in sorted(c)] for c in communities ]
    print('Kiểm tra chỗ này:', [[i  for i in sorted(c)] for c in communities ])
    return result


# def summarize_sentences(sentences: List[str]) -> str:
#     # Chia văn bản thành các segment
#     segments = split2(sentences)
#     print('Number of segments:', len(segments))
#     segment_texts = []
#     for segment in segments:
#         segment_texts.append(' '.join(segment)) # join các câu trong segment lại

#     return summarize("\n".join(segment_texts))

async def summarize_sentences(sentences: List[str], requirement:str, style:str, persona:str) -> str:
    # Chia văn bản thành các segment
    segments = split(sentences)
    #print('Number of segments:', len(segments))
    segment_texts = []
    for segment in segments:
        segment_texts.append(' '.join(segment)) # join các câu trong segment lại

    # Chia lại các segment thành các lô
    local_sums_batches = batch_segments(segment_texts) # Danh sách này chứa các list, mỗi list là 1 batch, gồm có các str là các segment

    num_batch = len(local_sums_batches)
    #print('Number of batches:', num_batch)
    if num_batch > 1:
        start = time.time()
        local_sum = []
        for batch in local_sums_batches:
            local_sum.append(await summarize('\n----\n'.join(batch), requirement, style, persona)) 
        end = time.time()
        # print('Time local sum (community):', end - start)
        merge = "\n\n".join(local_sum)
        #print('Merge:', merge)
        return await summarize(merge, requirement, style, persona)
        #return "\n\n".join(local_sum)
    return await summarize("\n----\n".join(local_sums_batches[0]), requirement, style, persona)
    
if __name__ == '__main__':
    text = """
            “Mềm hóa” ý thức chính trị quần chúng - thủ đoạn thâm hiểm của các thế lực thù địch-Bài 1: Tính chất tinh vi, nguy hiểm của thủ đoạn “mềm hóa” ý thức chính trị quần chúng

        Nhận thức, tình cảm, niềm tin và trách nhiệm chính trị của nhân dân đối với Đảng và chế độ xã hội chủ nghĩa (XHCN) là yếu tố có ý nghĩa sống còn, quyết định trực tiếp đến sự ổn định và phát triển của đất nước. Nhận rõ điều đó, các thế lực thù địch luôn tìm mọi cách tấn công vào tư tưởng của nhân dân bằng những thủ đoạn tinh vi, nhằm làm sai lệch nhận thức, phai nhạt niềm tin, lệch lạc thái độ chính trị, từng bước phá vỡ trận địa tư tưởng của Đảng từ bên trong. Trong đó, thủ đoạn “mềm hóa” ý thức chính trị là đặc biệt nguy hiểm, cần được nhận diện và đấu tranh kiên quyết.

        Thủ đoạn “mềm hóa” ý thức chính trị quần chúng là sự tấn công một cách có chủ đích của các thế lực thù địch thông qua các cách thức, biện pháp kín đáo, ngấm ngầm, gián tiếp nhằm làm suy giảm nhận thức, phai nhạt tình cảm, biến đổi niềm tin chính trị của nhân dân, làm cho người dân từng bước rơi vào trạng thái thờ ơ, vô cảm chính trị, suy giảm và mất niềm tin vào sự lãnh đạo của Đảng, vào con đường đi lên chủ nghĩa xã hội của đất nước.

        Nói cách khác, đây là thủ đoạn làm tan rã niềm tin của nhân dân bằng con đường phi cưỡng bức, dùng yếu tố phi chính trị để từng bước chi phối tư tưởng chính trị; không tạo ra sự đối đầu trực tiếp, không kích động bạo lực hay biểu hiện rõ ràng ngay lập tức, mà lặng lẽ len lỏi vào tư duy, làm thay đổi thái độ và hành vi của người dân đối với các vấn đề chính trị-xã hội của đất nước. Chính vì vậy, thủ đoạn này rất khó nắm bắt, khó nhận biết.

        Ở nước ta hiện nay, thủ đoạn làm “mềm hóa” ý thức chính trị của quần chúng đang được các thế lực thù địch thực hiện thông qua những hình thức chủ yếu sau:

        Cổ xúy lối sống tránh xa chính trị, không cần chính trị: Đây là biểu hiện cơ bản, phổ biến và rất nguy hiểm, bởi nó tấn công trực tiếp vào nhận thức và quan niệm của quần chúng về vai trò của chính trị trong đời sống. Bằng phương thức chung của thủ đoạn “mềm hóa”, các thế lực thù địch không trực tiếp kêu gọi nhân dân “tránh xa chính trị”, mà chúng thường thông qua các luồng truyền dẫn thông tin khác nhau để tạo ra sự đối lập giữa chính trị với đời sống, khiến cho người dân dần có cảm giác chính trị là những công việc “to lớn”, “đại sự”, là công việc của Nhà nước, của một nhóm nhỏ nhà lãnh đạo, còn nhân dân chỉ cần lo đời sống cá nhân. Chúng tán phát những “triết lý” kiểu như “cuộc sống là hữu hạn, vô thường, sẽ thật là hoài phí nếu không biết hưởng thụ”, từ đó khiến cho người dân, nhất là giới trẻ không còn hứng thú với chính trị, coi đó là việc nặng nề, nhàm chán. Lâu dần, sự xa rời chính trị sẽ tạo thành lối sống thờ ơ, vô cảm chính trị trong các tầng lớp nhân dân.

        Gieo rắc tư tưởng sợ chính trị, ngại chính trị: Nếu như phương thức thứ nhất nhằm làm cho quần chúng không quan tâm đến chính trị thì phương thức này tập trung vào việc tạo ra tâm lý e dè, sợ hãi khi nhắc đến các vấn đề chính trị-xã hội. Lợi dụng và xuyên tạc những vụ án xét xử các tổ chức, cá nhân phản động, chống phá chính quyền nhân dân (mà chúng gọi là “tù nhân lương tâm”), các thế lực thù địch ra sức truyền bá những quan điểm cho rằng ở Việt Nam “không có dân chủ”, “mọi thứ đều bị kiểm soát”, gieo rắc tâm lý cho rằng “chính trị là nguy hiểm, không nên dính dáng”, “nói về chính trị có thể bị trừng phạt”.

        Cùng với đó, chúng tìm cách suy diễn, xuyên tạc đường lối, quan điểm của Đảng, chính sách và pháp luật của Nhà nước, đặc biệt là những chính sách, pháp luật có liên quan đến quyền phát ngôn của nhân dân như Luật Tiếp cận thông tin; Luật Báo chí; Luật Bảo vệ bí mật nhà nước; Luật An ninh mạng..., khiến một bộ phận người dân hiểu sai, nảy sinh tâm lý e ngại, hoang mang, sợ bị liên lụy khi bày tỏ chính kiến. Lâu dần, tâm lý “tự kiểm duyệt” hình thành, khiến cho nhiều người chọn im lặng trước cái sai, cái xấu. Khi sợ hãi và thờ ơ lan rộng, xã hội sẽ thiếu những tiếng nói bảo vệ lẽ phải, tạo khoảng trống để tư tưởng sai trái dễ dàng thâm nhập, lan tỏa.

        Gieo rắc tâm lý bất lực chính trị: Đây là thủ đoạn mang tính chất phá hoại niềm tin từ bên trong, làm cho quần chúng dần chấp nhận thái độ buông xuôi trước các vấn đề chính trị-xã hội. Các thế lực thù địch tuyên truyền rằng “chính trị là chuyện riêng của quan chức, tiếng nói của dân đen không có ý nghĩa gì”, rằng “mọi thứ đã an bài”, “bầu cử chỉ là hình thức”, “dân chủ chỉ là thủ đoạn”... từ đó làm suy yếu động lực tham gia chính trị của người dân.

        Chúng lợi dụng những bất cập, khó khăn trong quá trình phát triển đất nước để khuếch đại sự thất vọng, gieo rắc tâm lý hoài nghi, bế tắc, khiến quần chúng mất niềm tin vào khả năng cải thiện và phát triển của chế độ. Khi tâm lý bất lực chính trị lan rộng, xã hội sẽ trở nên thụ động, nhân dân không còn muốn đấu tranh với các biểu hiện tiêu cực, không còn tin vào khả năng kiến tạo và phát triển của đất nước. Đây chính là bước đệm nguy hiểm dẫn đến nguy cơ “tự diễn biến”, “tự chuyển hóa”, làm suy yếu nội lực của chế độ từ bên trong.

        Gieo rắc tâm lý tìm kiếm sự mới mẻ chính trị: Thực tiễn cho thấy, không ai hoàn toàn vô cảm với chính trị theo nghĩa tuyệt đối thờ ơ hay không quan tâm đến các vấn đề chính trị-xã hội. Sự thờ ơ, vô cảm chính trị thực chất là một dạng thái độ, một dạng phản ứng chính trị được lựa chọn có chủ đích của những người đang gặp khủng hoảng về niềm tin chính trị.

        Đây là lúc người ta dễ tìm đến những luồng tư tưởng chính trị trái chiều nhất. Chính vì vậy, sau khi gieo vào quần chúng tâm lý bất lực, mất động lực, mất niềm tin với chế độ chính trị hiện tại của đất nước, bước tiếp theo các thế lực thù địch thực hiện là kích thích sự tò mò đối với những “giải pháp thay thế” được chúng khéo léo gợi ý, đề xuất.

        Thông qua các phương tiện, nhất là mạng xã hội, chúng vẽ nên một bức tranh hào nhoáng về các thể chế chính trị phương Tây, khẳng định rằng chỉ có đa nguyên, đa đảng mới mang lại dân chủ, tự do thực sự. Chúng cố tình so sánh phiến diện, tô hồng những mô hình chính trị ngoại lai trong khi bóp méo, xuyên tạc con đường phát triển của Việt Nam, làm cho một bộ phận quần chúng, đặc biệt là giới trẻ, nảy sinh tâm lý hoài nghi, muốn “đổi mới” bằng cách thử nghiệm những mô hình xa lạ. Đây là một thủ đoạn đặc biệt nguy hiểm, bởi nó không chỉ làm xói mòn niềm tin vào con đường XHCN mà còn tạo ra những nguy cơ bất ổn về tư tưởng, mở đường cho các hoạt động chống phá mang tính chất lật đổ.

        Nhìn tổng thể, thủ đoạn “mềm hóa” ý thức chính trị không phải là những hành động rời rạc, mà là một chiến lược được các thế lực thù địch triển khai có tổ chức, đồng bộ và tinh vi nhằm từng bước làm suy yếu ý thức chính trị của quần chúng nhân dân. Khi ý thức chính trị bị “mềm hóa”, hệ lụy trở nên đặc biệt nguy hiểm: Nhân dân dần đánh mất ý thức về quyền, nghĩa vụ công dân, thờ ơ với việc tham gia xây dựng, củng cố hệ thống chính trị, đồng thời làm suy giảm tinh thần trách nhiệm xã hội, làm xói mòn đạo đức, gia tăng chia rẽ và bất đồng. Đáng lo ngại hơn, khoảng trống niềm tin chính trị sẽ trở thành môi trường thuận lợi để các quan điểm sai trái, thù địch thâm nhập, chuyển hóa dần từ thờ ơ sang chống đối, đe dọa trực tiếp sự ổn định chính trị và an ninh quốc gia.

        Nhìn vào thực tiễn lịch sử, có thể nhận thấy, thủ đoạn “mềm hóa” ý thức chính trị quần chúng vốn dĩ đã được các thế lực thù địch, phản động sử dụng như một phương thức hữu hiệu để chống phá các nước XHCN. Nghiên cứu sự sụp đổ của mô hình chủ nghĩa xã hội ở Liên Xô và Đông Âu, người ta đã tìm ra những bằng chứng xác thực về một chiến lược chống phá “dài hơi” mà Mỹ và các lực lượng phản động đã tiến hành nhằm phá hoại nền tảng tư tưởng XHCN trong xã hội Xô viết lúc bấy giờ.

        Trong suốt cuộc “Chiến tranh lạnh”, đặc biệt là vào những năm 80, 90 của thế kỷ 20, âm mưu của Mỹ và các thế lực thù địch nhằm tạo ra sự thờ ơ, vô cảm chính trị trong nhân dân Liên Xô là một phần của chiến lược rộng lớn làm suy yếu và cuối cùng là lật đổ hệ thống Xô viết. Một trong những công cụ quan trọng trong chiến lược này là “Dự án Harvard”, được thực hiện trong giai đoạn cải tổ, với mục tiêu làm suy yếu hệ tư tưởng Mác-Lênin và thay thế nó bằng một hệ tư tưởng khác. Đây không chỉ là sự can thiệp vào nhận thức mà còn là cuộc chiến tranh tâm lý nhằm làm cho cả lãnh đạo Liên Xô lẫn quần chúng không nhận thức được sự nguy hiểm từ bên ngoài và không đủ khả năng đối phó.

        Phương Tây còn dày công xây dựng cả một ngành khoa học gọi là ngành Kremli học, chuyên nghiên cứu những đặc điểm cá nhân và khả năng tiềm ẩn của những nhân vật chủ chốt trong giới lãnh đạo ở Liên Xô, từ đó thao túng họ theo hướng có lợi cho lợi ích của phương Tây. Vào những năm cải tổ, Mỹ đã phát triển tới 285 trung tâm “Xô viết học” chuyên thu thập thông tin, hoạch định kế hoạch làm suy yếu, tiến tới lật đổ Liên Xô. Những nỗ lực này không chỉ tập trung vào giới lãnh đạo mà còn tác động đến quần chúng, khiến họ trở nên thờ ơ, mất đi sự quan tâm và trách nhiệm đối với các vấn đề chính trị và xã hội.

        Đặc biệt, không thể không nhắc đến Chỉ lệnh NSDD-75, được Tổng thống Hoa Kỳ Ronald Reagan ban hành tháng 1-1983, trong đó xác định rõ những cách thức tấn công vào mặt trận tư tưởng Xô viết nhằm tạo ra một trào lưu vô cảm chính trị trong xã hội, khiến người dân, đặc biệt là giới trẻ, xa rời các vấn đề chính trị, mất niềm tin vào chế độ. Bằng những thủ đoạn chống phá hết sức bài bản, tinh vi và thâm độc ấy, phương Tây, đứng đầu là Mỹ đã thành công trong việc gây mất ổn định nhận thức, mất thái độ trách nhiệm công dân vốn có của người dân Liên Xô đối với những đổi thay của đất nước, biến quần chúng chỉ còn là đám đông thuần túy, khiến cho Đảng và chính quyền Xô viết không còn điểm tựa, dẫn tới sụp đổ nhanh chóng.

        Thực tiễn lịch sử ấy là lời cảnh tỉnh cho bất cứ ai có thái độ chủ quan trước những âm mưu, thủ đoạn chống phá của kẻ thù; cho những ai còn hoài nghi về việc có hay không một âm mưu khiến cho nhân dân ta bị sao nhãng, thờ ơ, vô cảm chính trị; cho những ai còn nghĩ rằng “thế lực thù địch” chỉ đơn thuần là một “bóng ma” mà những người làm chính trị đang tự huyễn hoặc. Bất cứ khi nào chúng ta mất cảnh giác trước kẻ thù, quên đi việc nhận diện những âm mưu phá hoại đang ẩn giấu thì khi đó, kẻ thù đã tiến thêm được một bước trên con đường phá hoại sự nghiệp cách mạng của Đảng và nhân dân ta.

        Lời dạy của V.I.Lênin vẫn chưa bao giờ cũ: “Chừng nào người ta chưa biết phân biệt được lợi ích của giai cấp này hay của giai cấp khác,... thì trước sau bao giờ người ta cũng vẫn là kẻ ngốc nghếch bị người khác lừa bịp và tự lừa bịp mình về chính trị”.

            “Mềm hóa” ý thức chính trị quần chúng - thủ đoạn thâm hiểm của các thế lực thù địch - Bài 2: Giải pháp phòng, chống thủ đoạn nham hiểm hàng đầu (Tiếp theo và hết)

        V.I.Lênin từng chỉ rõ: “Điều quan trọng đối với chúng ta là thu hút toàn thể những người lao động, không trừ một ai tham gia vào việc quản lý nhà nước. Đó là một nhiệm vụ rất mực khó khăn. Nhưng một thiểu số người, tức là đảng, không thể thực hiện chủ nghĩa xã hội (CNXH) được. Chỉ có hàng chục triệu người, khi đã học được cách tự mình thiết lập CNXH, thì mới có thể thực hiện được CNXH”.

        Trong bối cảnh, yêu cầu và điều kiện mới của đất nước, để ngăn ngừa, đấu tranh làm thất bại mọi âm mưu, thủ đoạn chống phá của các thế lực thù địch, trong đó có thủ đoạn “mềm hóa” ý thức chính trị quần chúng, cần tập trung thực hiện đồng bộ các giải pháp.

        Một là, tăng cường công tác giáo dục chính trị-tư tưởng, nâng cao nhận thức, trách nhiệm của các tầng lớp nhân dân đối với vận mệnh và sự phát triển của đất nước, dân tộc.

        Đây là giải pháp rất quan trọng, giữ vai trò quyết định. Công tác giáo dục chính trị-tư tưởng là con đường, phương thức chủ yếu để xác lập, truyền bá và phát triển hệ tư tưởng của Đảng; góp phần nâng cao nhận thức, củng cố niềm tin của nhân dân đối với Đảng và chế độ; tạo nên sự thống nhất trong Đảng, sự đồng thuận trong nhân dân; đồng thời là vũ khí sắc bén tấn công lại sự phá hoại của các thế lực thù địch, phản động. V.I.Lênin từng nói: “Phải làm cho các cơ quan quyền lực trong thực tế là cơ quan quản lý phục vụ những người lao động biến thành cơ quan quản lý do những người lao động”. Chủ tịch Hồ Chí Minh cũng khẳng định: Công việc thành hay bại một phần lớn là do tư tưởng.

        Hiện nay, trước những yêu cầu mới của cách mạng và thách thức ngày càng lớn của cuộc đấu tranh tư tưởng-lý luận, công tác tuyên truyền, giáo dục chính trị-tư tưởng cho các tầng lớp nhân dân phải tiếp tục tăng cường. Nhiệm vụ trọng tâm của công tác này là đưa chủ trương, đường lối của Đảng, chính sách, pháp luật của Nhà nước vào cuộc sống; xây dựng sự đồng thuận, thống nhất cao về nhận thức, ý chí và hành động trong toàn Đảng, toàn dân, toàn quân. Quá trình nâng cao nhận thức phải gắn liền với bồi đắp tình cảm, củng cố niềm tin của nhân dân đối với Đảng, với chế độ xã hội chủ nghĩa (XHCN), tạo nên sự kết nối vững chắc “ý Đảng với lòng dân”; phải giúp cho nhân dân thấy rõ vị trí, vai trò trung tâm của mình trong mọi đường lối, chủ trương của Đảng, đồng thời ý thức được trách nhiệm của mình trong việc tham gia bảo vệ Đảng, Nhà nước, bảo vệ chế độ.

        Trong giai đoạn mới, công tác giáo dục chính trị-tư tưởng phải không ngừng đổi mới cả về nội dung, hình thức, biện pháp; làm cho nội dung giáo dục trở nên gần gũi với thực tiễn đời sống; hình thức, biện pháp linh hoạt, phù hợp với đặc điểm và nhận thức của từng đối tượng; gắn tuyên truyền, giáo dục với thuyết phục, động viên, khuyến khích các tầng lớp nhân dân tích cực tham gia các phong trào thi đua yêu nước, tạo nên đời sống chính trị sôi động, hăng hái trong toàn dân.

        Hai là, hoàn thiện đồng bộ hệ thống pháp luật, cơ chế, chính sách nhằm phát huy mạnh mẽ quyền làm chủ của nhân dân.

        Trong nhà nước pháp quyền XHCN, pháp luật không chỉ là công cụ quản lý mà còn là phương tiện để bảo vệ và hiện thực hóa các quyền, lợi ích chính đáng của người dân. Do đó, pháp luật, cơ chế, chính sách phải được thiết kế theo hướng “vì dân”, phản ánh đúng yêu cầu, nguyện vọng và lợi ích chính đáng của nhân dân; đồng thời tạo điều kiện để người dân có thể tham gia thực chất vào các quá trình ra quyết định, từ việc xây dựng chủ trương, chính sách đến thực thi và giám sát việc thực hiện.

        Phải thể chế hóa đầy đủ và đồng bộ các nguyên tắc “dân biết, dân bàn, dân làm, dân kiểm tra, dân giám sát, dân thụ hưởng” vào hệ thống pháp luật. Bên cạnh đó, cần gắn việc hoàn thiện hệ thống pháp luật, cơ chế, chính sách với quá trình tổ chức thực hiện của hệ thống chính trị. Trong bài viết “Phát huy tính Đảng trong xây dựng Nhà nước pháp quyền XHCN Việt Nam”, Tổng Bí thư, Chủ tịch nước Tô Lâm (nay là Tổng Bí thư) chỉ rõ: “Để có dân chủ thực chất thì bên cạnh việc phải có hệ thống pháp luật hoàn thiện theo các tiêu chí của nhà nước pháp quyền XHCN thì sự vận hành hiệu quả của hệ thống chính trị cũng phải đáp ứng, phù hợp với nguyên tắc thượng tôn Hiến pháp, pháp luật”.

        Ba là, đổi mới nội dung, phương thức hoạt động của hệ thống chính trị, đặc biệt ở cấp cơ sở để phát huy quyền làm chủ thật sự của nhân dân.

        Cấp cơ sở là nơi trực tiếp, thường xuyên tiếp xúc với nhân dân, là tuyến đầu trong tổ chức thực hiện các chủ trương, chính sách của Đảng, pháp luật của Nhà nước. Đây cũng là nơi quyền dân chủ của người dân được thể hiện rõ nét nhất, song cũng dễ bị xâm phạm nhất nếu bộ máy yếu kém, vận hành kém hiệu quả. Trong bối cảnh sắp xếp, kiện toàn tổ chức bộ máy hệ thống chính trị theo hướng tinh, gọn, hoạt động hiệu lực, hiệu quả, việc đổi mới hệ thống chính trị ở cơ sở càng phải đặt trọng tâm vào nâng cao năng lực lãnh đạo, sức chiến đấu và trách nhiệm nêu gương của cấp ủy, bảo đảm sự lãnh đạo của Đảng sát thực tiễn, gần dân và đáp ứng yêu cầu của nhân dân.

        Bộ máy hành chính chỉ thật sự “vì dân” khi không chỉ “gần dân” về địa lý, mà còn “gần dân” trong tư duy, phong cách, phương thức vận hành, biết lắng nghe, thấu hiểu và giải quyết kịp thời, thỏa đáng những nguyện vọng chính đáng của người dân. Việc xây dựng và nâng cao năng lực hoạt động của chính quyền cơ sở phải được coi là khâu đột phá trong quá trình tinh gọn tổ chức, bao gồm chuẩn hóa đội ngũ cán bộ, cải tiến quy trình làm việc, ứng dụng mạnh mẽ công nghệ số, tăng cường công khai, minh bạch và thiết lập cơ chế để người dân tham gia giám sát một cách thực chất. Chỉ khi cấp xã thực sự đủ năng lực, trách nhiệm và gần dân, thì phương châm “dân biết, dân bàn, dân làm, dân kiểm tra, dân giám sát, dân thụ hưởng” mới trở thành hiện thực. Đây cũng là giải pháp căn cơ để củng cố niềm tin, nâng cao ý thức chính trị của nhân dân, góp phần vô hiệu hóa thủ đoạn “mềm hóa” ý thức chính trị quần chúng mà các thế lực thù địch đang ráo riết thực hiện.

        Bốn là, nâng cao chất lượng chuyên môn, nghiệp vụ, đạo đức công vụ và trách nhiệm của đội ngũ cán bộ, công chức phục vụ nhân dân, tạo niềm tin và sự hài lòng của người dân đối với nhà nước và chính quyền các cấp.

        Thực tiễn cho thấy, sự thờ ơ, vô cảm chính trị của một bộ phận người dân không chỉ bắt nguồn từ tác động của các thế lực thù địch mà còn từ những trải nghiệm tiêu cực trong quá trình tiếp xúc, làm việc với những cán bộ thoái hóa biến chất, nhũng nhiễu, quan liêu, xa dân. Do đó, việc xây dựng đội ngũ cán bộ, công chức có trình độ, năng lực, đạo đức và trách nhiệm công vụ là giải pháp then chốt nhằm củng cố niềm tin của nhân dân vào hệ thống chính trị, vô hiệu hóa các âm mưu, thủ đoạn lợi dụng, xuyên tạc của kẻ thù. 

        Để đáp ứng yêu cầu đó, trước hết cần chú trọng nâng cao trình độ chuyên môn, nghiệp vụ của đội ngũ cán bộ, công chức, không dừng ở bằng cấp, chứng chỉ mà thể hiện ở năng lực thực thi công vụ, khả năng giải quyết những vấn đề thực tiễn phức tạp, nhất là ở cấp cơ sở. Người cán bộ không thể chỉ “đúng quy trình”, mà phải “hiểu việc”, “thuộc dân”, “sát dân”, “vì dân”. Cùng với đó, cần kiên quyết chấn chỉnh đạo đức công vụ, đấu tranh với biểu hiện vô cảm, thiếu trách nhiệm, quan liêu, “hành là chính”, làm xói mòn niềm tin của nhân dân. Một bộ máy mà ở đó người dân phải xin xỏ để được phục vụ, phải “biết điều” mới được việc thì không thể là bộ máy dân chủ, càng không thể là công cụ thực hiện quyền làm chủ của nhân dân.

        Vì vậy, phải xác lập nguyên tắc lấy sự hài lòng của nhân dân làm thước đo hiệu quả hoạt động của bộ máy và của từng cán bộ, công chức. Muốn vậy, cần chuyển tư duy quản lý từ “mệnh lệnh hành chính” sang “phục vụ và đối thoại”, từ áp đặt từ trên xuống sang lắng nghe từ dưới lên; đồng thời thiết lập cơ chế để nhân dân trực tiếp tham gia giám sát, đánh giá cán bộ thông qua các kênh khảo sát độc lập, phản biện xã hội, tiếp xúc cử tri và đối thoại định kỳ tại cơ sở. Chỉ khi cán bộ thực sự chịu sự giám sát của nhân dân thì trách nhiệm mới không còn hình thức, đạo đức công vụ mới không chỉ là khẩu hiệu, và niềm tin chính trị của nhân dân mới được củng cố vững chắc.

        Năm là, tăng cường quản lý các phương tiện truyền thông, mạng xã hội, kịp thời loại bỏ những nội dung xấu độc, tiêu cực, “trong lành hóa” môi trường mạng.

        Hiện nay, không gian mạng đang trở thành môi trường lý tưởng cho các thế lực phản động, cơ hội chính trị, các phần tử cực đoan lợi dụng để tung tin giả, kích động chống phá, gieo rắc tâm lý tiêu cực, hoài nghi, thậm chí thù ghét chế độ. Nếu không quản lý tốt, không kịp thời “lọc độc-kháng độc”, thì không gian mạng sẽ trở thành “vùng nhiễm độc mềm”, đầu độc tư tưởng, gây rối loạn nhận thức, xói mòn lòng tin của nhân dân. Do đó, nhiệm vụ đầu tiên là tăng cường năng lực quản lý, giám sát và điều tiết không gian mạng, cả về mặt thể chế pháp luật lẫn công nghệ kỹ thuật. Phải có những quy định chặt chẽ, đồng bộ về trách nhiệm của các nền tảng mạng xã hội, các tổ chức cung cấp dịch vụ xuyên biên giới, bảo đảm chủ quyền số quốc gia. Đồng thời, cần phát triển công cụ giám sát, cảnh báo sớm, xử lý nhanh, gỡ bỏ kịp thời các thông tin xấu độc, xuyên tạc, bịa đặt, kích động thù hận, vi phạm thuần phong mỹ tục, xâm hại đến an ninh tư tưởng và văn hóa.

        Cần xây dựng chiến lược chủ động sử dụng mạng xã hội như một công cụ để khơi dậy lòng tự hào, tự tôn dân tộc và ý thức trách nhiệm công dân, nhất là với thế hệ trẻ. Không chỉ là tuyên truyền một chiều, mà phải đổi mới nội dung, phương thức, phong cách truyền thông từ khô cứng sang sinh động, từ hàn lâm sang gần gũi, từ áp đặt sang đối thoại, từ phòng thủ sang chủ động “chiếm lĩnh trận địa thông tin”. Các cơ quan báo chí, truyền thông chính thống tăng cường hiện diện trên mạng xã hội, xây dựng đội ngũ “người phát ngôn số”, KOLs chính luận, lan tỏa thông điệp tích cực bằng nhiều hình thức sáng tạo, hấp dẫn, gắn với những giá trị văn hóa truyền thống, những nét đẹp của con người Việt Nam.

        Có thể nói, “mềm hóa” ý thức chính trị của quần chúng là thủ đoạn thâm hiểm và đầy tinh vi mà các thế lực thù địch ráo riết thực hiện nhằm làm suy yếu nền tảng tư tưởng, bào mòn lòng tin và triệt tiêu sức đề kháng của người dân. Đấu tranh với thủ đoạn này không chỉ là nhiệm vụ của lực lượng chuyên trách mà là trách nhiệm chung của cả hệ thống chính trị và từng công dân yêu nước. Cảnh giác, chủ động nhận diện và phản bác, đồng thời không ngừng nâng cao dân trí, bồi đắp lòng tin, củng cố bản lĩnh chính trị chính là “lá chắn” vững chắc để bảo vệ Đảng, bảo vệ chế độ, giữ vững con đường đi lên CNXH.
            """

    with pymupdf.open('/workspace/storage-shared/nlp/text-sum-hub/hapv14/textsum/book2.pdf') as pdf:
        text = "\n\n".join(page.get_text() for page in pdf)
    sentences = underthesea.sent_tokenize(text)
    # print(f"Số câu: {len(sentences)}")

    # start = time.time()
    # segments = split2(sentences, algorithm="leiden-modularity")
    # end = time.time()
    # print(f"Time (leiden-modularity): {end - start}")
    # pprint(segments)
    print(summarize_sentences(sentences))

    # start = time.time()
    # clusters = to_communities(sentences, algorithm="leiden-significance", lang='vi')
    # end = time.time()
    # print(f"Time (leiden-significance): {end - start}")
    # pprint(clusters)
    #
    # start = time.time()
    # clusters = to_communities(sentences, algorithm="leiden-surprise", lang='vi')
    # end = time.time()
    # print(f"Time (leiden-surprise): {end - start}")
    # pprint(clusters)
    #
    # start = time.time()
    # clusters = to_communities(sentences, algorithm="louvain", lang='vi')
    # end = time.time()
    # print(f"Time (louvain): {end - start}")
    # pprint(clusters)

    # start = time.time()
    # clusters = to_communities(sentences, algorithm="girvan-newman", lang='vi')
    # end = time.time()
    # print(f"Time (girvan-newman): {end - start}")
    # pprint(clusters)

