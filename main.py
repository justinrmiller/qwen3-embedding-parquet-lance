#!/usr/bin/env python3
"""
Wikipedia Dataset Embedding Pipeline

This script processes Wikipedia datasets, generates embeddings using Qwen3-Embedding-0.6B,
and saves the results to Parquet and/or Lance format for efficient storage and retrieval.
Lance format includes automatic vector indexing for fast similarity search.

Requirements:
    - transformers>=4.51.0
    - torch
    - datasets
    - pandas
    - pyarrow
    - lancedb
    - tqdm
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import lancedb
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import Dataset, load_dataset
from torch import Tensor
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('wikipedia_embedding.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


class WikipediaEmbeddingProcessor:
    """
    Processes Wikipedia datasets and generates embeddings using Qwen3-Embedding-0.6B model.
    """
    
    def __init__(
        self,
        model_name: str = 'Qwen/Qwen3-Embedding-0.6B',
        max_length: int = 1024,
        batch_size: int = 32,
        device: Optional[str] = None,
        use_flash_attention: bool = False,
        dtype: torch.dtype = torch.float32
    ) -> None:
        """
        Initialize the Wikipedia embedding processor.
        
        Args:
            model_name: HuggingFace model identifier
            max_length: Maximum sequence length for tokenization
            batch_size: Batch size for processing
            device: Device to use ('cuda', 'cpu', or None for auto-detection)
            use_flash_attention: Whether to use flash attention for better performance
            dtype: Data type for model weights
        """
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.dtype = dtype
        
        # Set device
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device('cuda')
            elif torch.backends.mps.is_available():
                self.device = torch.device('mps')
            else:
                self.device = torch.device('cpu')
        else:
            self.device = torch.device(device)
        
        logger.info(f"Using device: {self.device}")
        
        # Load tokenizer and model
        self._load_model(use_flash_attention)
    
    def _load_model(self, use_flash_attention: bool) -> None:
        """Load the tokenizer and model."""
        try:
            logger.info(f"Loading tokenizer: {self.model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                padding_side='left'
            )
            
            logger.info(f"Loading model: {self.model_name}")
            if use_flash_attention and torch.cuda.is_available():
                self.model = AutoModel.from_pretrained(
                    self.model_name,
                    attn_implementation="flash_attention_2",
                    torch_dtype=self.dtype
                ).to(self.device)
            else:
                self.model = AutoModel.from_pretrained(
                    self.model_name,
                    torch_dtype=self.dtype
                ).to(self.device)
            
            self.model.eval()  # Set to evaluation mode
            logger.info("Model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    @staticmethod
    def last_token_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
        """
        Pool the last token from the hidden states based on attention mask.
        
        Args:
            last_hidden_states: Hidden states from the model
            attention_mask: Attention mask for the input
            
        Returns:
            Pooled embeddings
        """
        left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
        if left_padding:
            return last_hidden_states[:, -1]
        else:
            sequence_lengths = attention_mask.sum(dim=1) - 1
            batch_size = last_hidden_states.shape[0]
            return last_hidden_states[
                torch.arange(batch_size, device=last_hidden_states.device), 
                sequence_lengths
            ]
    
    def get_detailed_instruct(self, task_description: str, query: str) -> str:
        """
        Format instruction for the embedding model.
        
        Args:
            task_description: Description of the task
            query: Query text
            
        Returns:
            Formatted instruction string
        """
        return f'Instruct: {task_description}\nQuery:{query}'
    
    def embed_texts(self, texts: List[str], add_instruction: bool = False) -> Tensor:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of texts to embed
            add_instruction: Whether to add task instruction to texts
            
        Returns:
            Normalized embeddings tensor
        """
        if add_instruction:
            task_description = 'Retrieve relevant passages for semantic search and retrieval'
            texts = [self.get_detailed_instruct(task_description, text) for text in texts]
        
        # Tokenize inputs
        batch_dict = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        batch_dict = {k: v.to(self.device) for k, v in batch_dict.items()}
        
        # Generate embeddings
        with torch.no_grad():
            outputs = self.model(**batch_dict)
            embeddings = self.last_token_pool(
                outputs.last_hidden_state, 
                batch_dict['attention_mask']
            )
            # Normalize embeddings
            embeddings = F.normalize(embeddings, p=2, dim=1)
        
        return embeddings
    
    def process_batch(
        self, 
        batch: Dict[str, List], 
        text_column: str = 'text',
        add_instruction: bool = False
    ) -> Dict[str, List]:
        """
        Process a batch of data and generate embeddings.
        
        Args:
            batch: Batch of data containing text and metadata
            text_column: Name of the column containing text data
            add_instruction: Whether to add task instruction
            
        Returns:
            Batch with added embeddings
        """
        try:
            texts = batch[text_column]
            embeddings = self.embed_texts(texts, add_instruction=add_instruction)
            
            # Convert embeddings to CPU and list format for storage
            batch['embeddings'] = embeddings.cpu().numpy().tolist()
            
        except Exception as e:
            logger.error(f"Error processing batch: {e}")
            # Return empty embeddings if processing fails
            batch['embeddings'] = [None] * len(batch[text_column])
        
        return batch
    
    def load_wikipedia_dataset(
        self, 
        dataset_name: str = "wikimedia/wikipedia",
        dataset_config: str = "20231101.en",
        split: str = "train",
        streaming: bool = False,
        max_samples: Optional[int] = None
    ) -> Dataset:
        """
        Load Wikipedia dataset from HuggingFace datasets.
        
        Args:
            dataset_name: Name of the dataset
            dataset_config: Configuration/version of the dataset
            split: Dataset split to load
            streaming: Whether to use streaming mode
            max_samples: Maximum number of samples to process (None for all)
            
        Returns:
            Loaded dataset
        """
        logger.info(f"Loading dataset: {dataset_name} ({dataset_config})")
        
        try:
            dataset = load_dataset(
                dataset_name,
                dataset_config,
                split=split,
                streaming=streaming
            )
            
            if max_samples and not streaming:
                dataset = dataset.select(range(min(max_samples, len(dataset))))
                logger.info(f"Limited dataset to {len(dataset)} samples")
            
            return dataset
            
        except Exception as e:
            logger.error(f"Failed to load dataset: {e}")
            raise
    
    def process_dataset(
        self,
        dataset: Dataset,
        output_dir: str,
        text_column: str = "text",
        id_column: str = "id",
        title_column: str = "title",
        add_instruction: bool = False,
        chunk_size: int = 1000,  # Smaller chunks to reduce memory usage
        output_format: str = "parquet"  # "parquet", "lance", or "both"
    ) -> None:
        """
        Process the entire dataset and save embeddings to parquet and/or lance files.

        Args:
            dataset: Dataset to process
            output_dir: Directory to save output files
            text_column: Column containing text data
            id_column: Column containing document IDs
            title_column: Column containing document titles
            add_instruction: Whether to add task instruction to texts
            chunk_size: Number of samples per output file (for parquet) or per batch write (for lance)
            output_format: Output format - "parquet", "lance", or "both"
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Validate output format
        if output_format not in ["parquet", "lance", "both"]:
            raise ValueError(f"Invalid output_format: {output_format}. Must be 'parquet', 'lance', or 'both'")

        logger.info(f"Processing dataset and saving to {output_path} (format: {output_format})")
        
        # Process dataset in batches WITHOUT using .map() to avoid loading everything
        processed_data = []
        file_counter = 0
        batch_data = []
        
        # Process samples one by one or in small batches to avoid memory buildup
        for i, sample in enumerate(tqdm(dataset, desc="Processing samples")):
            batch_data.append(sample)
            
            # Process batch when it reaches batch_size
            if len(batch_data) >= self.batch_size:
                # Create batch dictionary
                batch = {key: [item[key] for item in batch_data] for key in batch_data[0].keys()}
                
                # Process the batch
                processed_batch = self.process_batch(
                    batch, 
                    text_column=text_column,
                    add_instruction=add_instruction
                )
                
                # Add processed samples to our data
                for j, embedding in enumerate(processed_batch['embeddings']):
                    if embedding is not None:  # Skip failed embeddings
                        data_row = {
                            'id': processed_batch.get(id_column, [f"doc_{i-len(batch_data)+j+1}"])[j],
                            'title': processed_batch.get(title_column, [''])[j],
                            'text': processed_batch[text_column][j],
                            'embedding': embedding
                        }
                        processed_data.append(data_row)
                
                # Clear batch data to free memory
                batch_data = []
                
                # Save chunk when reaching chunk_size
                if len(processed_data) >= chunk_size:
                    if output_format in ["parquet", "both"]:
                        self._save_chunk(processed_data, output_path, file_counter)
                    if output_format in ["lance", "both"]:
                        self._save_to_lance(processed_data, output_path)
                    processed_data = []  # Clear to free memory
                    file_counter += 1

                    # Force garbage collection
                    import gc
                    gc.collect()
                    torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        # Process remaining batch data
        if batch_data:
            batch = {key: [item[key] for item in batch_data] for key in batch_data[0].keys()}
            processed_batch = self.process_batch(
                batch, 
                text_column=text_column,
                add_instruction=add_instruction
            )
            
            for j, embedding in enumerate(processed_batch['embeddings']):
                if embedding is not None:
                    data_row = {
                        'id': processed_batch.get(id_column, [f"doc_final_{j}"])[j],
                        'title': processed_batch.get(title_column, [''])[j],
                        'text': processed_batch[text_column][j],
                        'embedding': embedding
                    }
                    processed_data.append(data_row)
        
        # Save remaining data
        if processed_data:
            if output_format in ["parquet", "both"]:
                self._save_chunk(processed_data, output_path, file_counter)
            if output_format in ["lance", "both"]:
                self._save_to_lance(processed_data, output_path)

        if output_format == "parquet":
            logger.info(f"Processing complete. Saved {file_counter + 1} parquet files.")
        elif output_format == "lance":
            logger.info(f"Processing complete. Saved to Lance database at {output_path}")
        else:
            logger.info(f"Processing complete. Saved {file_counter + 1} parquet files and Lance database.")
    
    def _save_chunk(
        self,
        data: List[Dict],
        output_path: Path,
        file_counter: int
    ) -> None:
        """Save a chunk of data to parquet file."""
        df = pd.DataFrame(data)
        filename = output_path / f"wikipedia_embeddings_chunk_{file_counter:04d}.parquet"

        try:
            df.to_parquet(filename, index=False, engine='pyarrow')
            logger.info(f"Saved {len(data)} samples to {filename}")
        except Exception as e:
            logger.error(f"Failed to save chunk {file_counter}: {e}")

    def _save_to_lance(
        self,
        data: List[Dict],
        output_path: Path,
        table_name: str = "wikipedia_embeddings",
        index_metric: str = "cosine",
        num_partitions: int = 256,
        num_sub_vectors: int = 96
    ) -> None:
        """
        Save data to Lance format with vector index on embeddings.

        Args:
            data: List of dictionaries containing id, title, text, and embedding
            output_path: Path to Lance database directory
            table_name: Name of the table in Lance database
            index_metric: Distance metric for the index (cosine, l2, dot)
            num_partitions: Number of IVF partitions for the index
            num_sub_vectors: Number of sub-vectors for product quantization
        """
        try:
            df = pd.DataFrame(data)

            # Connect to Lance database (creates if doesn't exist)
            db = lancedb.connect(str(output_path))

            # Check if table exists
            table_names = db.table_names()

            if table_name in table_names:
                # Append to existing table
                table = db.open_table(table_name)
                table.add(df)
                logger.info(f"Appended {len(data)} samples to existing Lance table '{table_name}'")
            else:
                # Create new table
                table = db.create_table(table_name, df)
                logger.info(f"Created new Lance table '{table_name}' with {len(data)} samples")

            # Create vector index on the embedding column
            # Only create index if we have enough data (recommended: at least 256 rows)
            row_count = table.count_rows()
            if row_count >= num_partitions:
                logger.info(f"Creating vector index on '{table_name}' with {row_count} rows...")
                table.create_index(
                    metric=index_metric,
                    num_partitions=num_partitions,
                    num_sub_vectors=num_sub_vectors,
                    vector_column_name="embedding"
                )
                logger.info(f"Vector index created successfully on '{table_name}'")
            else:
                logger.info(
                    f"Skipping index creation - table has {row_count} rows "
                    f"(minimum {num_partitions} recommended)"
                )

        except Exception as e:
            logger.error(f"Failed to save to Lance: {e}")
            raise


def main() -> None:
    """Main function to run the embedding pipeline."""
    parser = argparse.ArgumentParser(
        description="Generate embeddings for Wikipedia dataset and save to parquet"
    )
    
    parser.add_argument(
        '--dataset-name',
        type=str,
        default='wikimedia/wikipedia',
        help='HuggingFace dataset name'
    )
    
    parser.add_argument(
        '--dataset-config',
        type=str,
        default='20231101.en',
        help='Dataset configuration/version'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        required=True,
        help='Output directory for parquet files'
    )
    
    parser.add_argument(
        '--max-samples',
        type=int,
        default=None,
        help='Maximum number of samples to process'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=1,
        help='Batch size for processing'
    )
    
    parser.add_argument(
        '--chunk-size',
        type=int,
        default=100,
        help='Number of samples per output file'
    )
    
    parser.add_argument(
        '--max-length',
        type=int,
        default=4096,
        help='Maximum sequence length'
    )
    
    parser.add_argument(
        '--text-column',
        type=str,
        default='text',
        help='Column name containing text data'
    )
    
    parser.add_argument(
        '--add-instruction',
        action='store_true',
        help='Add task instruction to texts before embedding'
    )
    
    parser.add_argument(
        '--use-flash-attention',
        action='store_true',
        help='Use flash attention for better performance'
    )
    
    parser.add_argument(
        '--streaming',
        action='store_true',
        default=True,
        help='Use streaming mode to reduce memory usage'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Device to use (cuda/mps/cpu)'
    )

    parser.add_argument(
        '--output-format',
        type=str,
        default='parquet',
        choices=['parquet', 'lance', 'both'],
        help='Output format: "parquet" (default), "lance", or "both"'
    )

    args = parser.parse_args()
    
    # Initialize processor
    processor = WikipediaEmbeddingProcessor(
        max_length=args.max_length,
        batch_size=args.batch_size,
        device=args.device,
        use_flash_attention=args.use_flash_attention,
        dtype=torch.float16 if args.use_flash_attention else torch.float32
    )
    
    # Load dataset
    dataset = processor.load_wikipedia_dataset(
        dataset_name=args.dataset_name,
        dataset_config=args.dataset_config,
        max_samples=args.max_samples
    )
    
    # Process dataset
    processor.process_dataset(
        dataset=dataset,
        output_dir=args.output_dir,
        text_column=args.text_column,
        add_instruction=args.add_instruction,
        chunk_size=args.chunk_size,
        output_format=args.output_format
    )


if __name__ == "__main__":
    main()