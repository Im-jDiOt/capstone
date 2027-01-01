The five test.txt files are extracted from the official ESTANet release by EgoPER author Shih-Po Lee, `data_info/video_list.json`, using each EgoPER task's `test_session_set`.

Source: https://github.com/robert80203/ESTANet/blob/main/data_info/video_list.json
Blob SHA: 7cc066170bb68c6484dc44d188d99418e427cd34

The ESTANet paper (§4.1) states that it uses the given EgoPER training/test split. The 188 extracted IDs are unique and all appear in the locally available original EgoPER annotations. By file name, 173 are error recordings and 15 are normal recordings. We have not independently compared them to ZeProM's unpublished per-video test list.

Coffee: 38, oatmeal: 35, pinwheels: 45, quesadilla: 35, tea: 35.

`i3d_frame_lengths.json` contains only the 188 corresponding I3D feature-array lengths, read from the original EgoPER feature archive. The frame lengths are used at 10 Hz for EgoPER-v1 evaluation; the file contains no video content or ground-truth mistake labels.
