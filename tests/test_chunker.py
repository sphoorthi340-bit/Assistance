import unittest
from configs.settings import JarvisSettings
from knowledge.chunker import MetadataAwareChunker


class ChunkerTests(unittest.TestCase):
    def chunker(self, size=10, overlap=2, minimum=5):
        settings = JarvisSettings()
        settings.knowledge.chunk_size = size
        settings.knowledge.chunk_overlap = overlap
        settings.knowledge.min_chunk_size = minimum
        return MetadataAwareChunker(settings)

    def test_long_paragraph_is_bounded_without_losing_words(self):
        words = [f'word{i}' for i in range(101)]
        chunks = self.chunker().chunk_document(' '.join(words))
        bodies = [chunk.text.split('\n\n', 1)[1].split() for chunk in chunks]
        self.assertTrue(all(len(body) <= 10 for body in bodies))
        restored = bodies[0] + [word for body in bodies[1:] for word in body[2:]]
        self.assertEqual(restored, words)

    def test_exact_boundary_has_no_overlap_only_tail(self):
        chunks = self.chunker().chunk_document(' '.join(['word'] * 10))
        self.assertEqual(len(chunks), 1)

    def test_metadata_does_not_apply_next_section_to_previous_words(self):
        metadata = {'title': 'Fixture', 'source_path': 'fixture.md'}
        chunks = self.chunker(size=100,minimum=0).chunk_document('# First\nold section\n\n--- Page 2 ---\n\n# Second\nnew section', metadata)
        self.assertEqual(chunks[0].metadata['heading'], 'First')
        self.assertEqual(chunks[0].metadata['page'], 1)
        self.assertNotIn('new section', chunks[0].text)
        self.assertEqual(chunks[-1].metadata['heading'], 'Second')
        self.assertEqual(chunks[-1].metadata['page'], 2)
        self.assertEqual(metadata, {'title': 'Fixture', 'source_path': 'fixture.md'})

    def test_empty_and_invalid_configuration(self):
        self.assertEqual(self.chunker().chunk_document(' \n\n'), [])
        for chunker in [self.chunker(size=0,overlap=0), self.chunker(overlap=10), self.chunker(minimum=11)]:
            with self.assertRaises(ValueError):
                chunker.chunk_document('fixture')
