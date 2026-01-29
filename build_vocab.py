#!/usr/bin/env python
"""
Neural SPARQL Machines - Vocabulary Builder.

This script builds a vocabulary from a text file and outputs it to stdout.
Updated to use tf.keras.preprocessing instead of deprecated tensorflow.contrib.learn.

'SPARQL as a Foreign Language' by Tommaso Soru and Edgard Marx et al., SEMANTiCS 2017
https://arxiv.org/abs/1708.07624

Version 2.0.0
"""
import sys
import io
import re
import unicodedata
from collections import Counter


def unicode_to_ascii(s):
    """Convert unicode string to ASCII."""
    return ''.join(c for c in unicodedata.normalize('NFD', s)
                   if unicodedata.category(c) != 'Mn')


def preprocess_sentence(w):
    """Preprocess a sentence for tokenization."""
    w = unicode_to_ascii(w.strip())
    
    # Creating a space between a word and the punctuation following it
    w = re.sub(r"([?.!,¿])", r" \1 ", w)
    w = re.sub(r'[" "]+', " ", w)
    
    # Keep only alphanumeric, punctuation, and underscores
    w = re.sub(r"[^a-zA-Z0-9?.!,¿_<>]+", " ", w)
    
    w = w.strip()
    return w


def tokenize(text):
    """
    Simple tokenizer that splits text on whitespace.
    This replaces the deprecated tensorflow.contrib.learn.preprocessing.text.tokenizer.
    """
    return text.split()


def build_vocabulary(file_path, max_vocab_size=None):
    """
    Build vocabulary from a text file using tf.data compatible approach.
    
    This replaces the deprecated tensorflow.contrib.learn.preprocessing.VocabularyProcessor.
    
    Args:
        file_path: Path to the input text file
        max_vocab_size: Maximum vocabulary size (optional)
    
    Returns:
        List of vocabulary words
    """
    word_counts = Counter()
    
    # Read and process the file
    with io.open(file_path, encoding='utf-8') as f:
        for line in f:
            # Preprocess and tokenize
            processed = preprocess_sentence(line)
            tokens = tokenize(processed)
            word_counts.update(tokens)
    
    # Sort by frequency (most common first)
    if max_vocab_size:
        vocab = [word for word, count in word_counts.most_common(max_vocab_size)]
    else:
        vocab = [word for word, count in word_counts.most_common()]
    
    return vocab


def main():
    if len(sys.argv) < 2:
        print("Usage: python build_vocab.py <input_file> [max_vocab_size]", file=sys.stderr)
        print("Example: python build_vocab.py data/monument_300/data_300.en > data/monument_300/vocab.en", file=sys.stderr)
        sys.exit(1)
    
    input_file = sys.argv[1]
    max_vocab_size = int(sys.argv[2]) if len(sys.argv) > 2 else None
    
    try:
        vocab = build_vocabulary(input_file, max_vocab_size)
        
        # Output vocabulary (one word per line) to stdout
        for word in vocab:
            print(word)
            
    except FileNotFoundError:
        print(f"Error: File '{input_file}' not found.", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
