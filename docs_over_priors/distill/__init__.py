"""Verified teacher distillation: hosted open-weight teachers answer prompts the student never solves.

Teacher answers are untrusted code. They are scored only in the Modal scoring container and enter the training data
only if they pass and match the student's answer format.
"""
