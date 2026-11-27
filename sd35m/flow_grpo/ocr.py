import zlib
assert zlib.decompress(zlib.compress(b"warmup")) == b"warmup"

from paddleocr import PaddleOCR
import torch
import numpy as np
from Levenshtein import distance
from typing import Any, List, Union, Tuple
from PIL import Image

from flow_grpo.ocr_metrics import ocr_text_metrics


class OcrScorer:
    def __init__(self, use_gpu: bool = False):
        """
        OCR reward calculator
        :param use_gpu: Whether to use GPU acceleration for PaddleOCR
        """
        self.ocr = PaddleOCR(
            use_angle_cls=False,
            lang="en",
            use_gpu=use_gpu,
            show_log=False  # Disable unnecessary log output
        )

    @torch.no_grad()
    def score_details(
        self,
        images: Union[List[Image.Image], List[np.ndarray]],
        prompts: List[str],
    ) -> list[dict[str, Any]]:
        """Recognize a batch and return reusable OCR text and diagnostics.

        Args:
            images: PIL images or ``[H, W, C]`` NumPy arrays. Batch length
                must match ``prompts``.
            prompts: Text-to-image prompts whose first quoted span is the
                expected rendering target.

        Returns:
            One metric mapping per image in input order. See
            ``ocr_text_metrics`` for fields and metric semantics.

        Raises:
            AssertionError: If image and prompt batch lengths differ.
            IndexError: If a prompt has no quoted target span.
        """
        targets = [prompt.split('"')[1] for prompt in prompts]
        assert len(images) == len(targets), (
            "Images and prompts must have the same length"
        )
        results: list[dict[str, Any]] = []
        for image, target in zip(images, targets):
            if isinstance(image, Image.Image):
                image = np.array(image)
            try:
                output = self.ocr.ocr(image, cls=False)
                recognized_text = (
                    "".join(
                        result[1][0] if result[1][1] > 0 else ""
                        for result in output[0]
                    )
                    if output[0]
                    else ""
                )
            except Exception as error:
                print(f"OCR processing failed: {str(error)}")
                recognized_text = ""
            results.append(ocr_text_metrics(target, recognized_text))
        return results

    @torch.no_grad()
    def __call__(
        self,
        images: Union[List[Image.Image], List[np.ndarray]],
        prompts: List[str],
    ) -> list[float]:
        """Return the historical FlowGRPO OCR reward for an image batch.

        Args:
            images: PIL images or ``[H, W, C]`` NumPy arrays.
            prompts: Prompts containing the expected text in double quotes.

        Returns:
            Historical OCR rewards in input order, one finite float in
            ``[0, 1]`` per image.
        """
        return [
            float(result["ocr_reward"])
            for result in self.score_details(images, prompts)
        ]

class OcrScorer_video_or_image:
    def __init__(self, use_gpu: bool = False):
        """
        OCR reward calculator
        :param use_gpu: Whether to use GPU acceleration for PaddleOCR
        """
        self.ocr = PaddleOCR(
            use_angle_cls=False,
            lang="en",
            use_gpu=use_gpu,
            show_log=False  # Disable unnecessary log output
        )
        self.frame_interval = 4

    @torch.no_grad()
    def __call__(self, images: Union[List[Image.Image], List[np.ndarray]], prompts: List[str]) -> Tuple[List[float], torch.Tensor]:
        """
        :param images: List of images or videos (each video as np.ndarray of shape [F, H, W, C])
        :param prompts: List of prompts containing target text
        :return: (List of OCR rewards, Tensor of attention regions)
        """
        prompts = [prompt.split('"')[1] for prompt in prompts]
        assert len(images) == len(prompts), "Mismatch between images and prompts."

        rewards = []
        for img, prompt in zip(images, prompts):
            prompt = prompt.replace(' ', '').lower()
            frame_rewards = []

            # Handle video: shape (F, H, W, C)
            if isinstance(img, np.ndarray) and img.ndim == 4:
                sampled_frames = img[::self.frame_interval]
            else:
                sampled_frames = [img]

            for frame in sampled_frames:
                region = None
                if isinstance(frame, Image.Image):
                    frame = np.array(frame)
                try:
                    result = self.ocr.ocr(frame, cls=False)
                    text = ''.join([res[1][0] if res[1][1] > 0 else '' for res in result[0]]) if result[0] else ''
                    text = text.replace(' ', '').lower()

                    dist = distance(text, prompt)
                    dist = min(dist, len(prompt))
    
                except Exception as e:
                    print(f"OCR failed on frame: {e}")
                    dist = len(prompt)

                reward = 1 - dist / len(prompt)
                if reward > 0:
                    frame_rewards.append(reward)

            if frame_rewards:
                rewards.append(sum(frame_rewards) / len(frame_rewards))
            else:
                rewards.append(0.0)

        return rewards

if __name__ == "__main__":
    example_image_path = "media_images_eval_images_499_ef42de47b8ec98892954.jpg"
    example_image = Image.open(example_image_path)
    example_prompt = 'New York Skyline with "Hello World" written with fireworks on the sky'
    # Instantiate scorer
    scorer = OcrScorer(use_gpu=False)

    # Call scorer and print result
    reward = scorer([example_image], [example_prompt])
    print(f"OCR Reward: {reward}")