import synonyms

TEXT_FILES = ["wp.txt", "sw.txt"]
TEST_FILE = "test.txt"

semantic_descriptors = synonyms.build_semantic_descriptors_from_files(TEXT_FILES)
result = synonyms.run_similarity_test(TEST_FILE, semantic_descriptors, synonyms.cosine_similarity)

print(result)
