# Biography checkpoints

[Release v1.0.0](https://github.com/ifncao/knowledge-editing-locality/releases/tag/v1.0.0) provides one asset per checkpoint and training-input file. Together the 32 assets contain the sixteen acquired model checkpoints, eight pretraining endpoints, and eight continuation input files. An individual world takes about 1.49 GB. The complete set takes about 11.9 GB.

Run the downloader with an authenticated GitHub CLI and Python 3.12 or newer.

~~~sh
python checkpoints/download.py --world 18101 --output ./weights
~~~

This reconstructs the original directory structure. It verifies each file against [CHECKPOINTS.json](CHECKPOINTS.json). To download every world, omit the world option. For the model replay command, see the [Engram guide](../supplement/engram/README.md).
