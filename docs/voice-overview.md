# The voice

[Lapilli](../README.md) · [Français](voice-overview.fr.md)

Click the microphone in the chat, and talk. It hears when you have finished, answers aloud, and stops when you interrupt it.
What is said is written in the chat as a typed conversation is, and you can go on typing in it.

**[The voice, step by step](voice-tutorial.md)**: from nothing to a conversation, then to your phone, in ten minutes.

<p align="center"><img src="img/lapilli-voice.png" alt="A spoken conversation in the chat: three questions heard and answered, and the orb of the voice while it speaks" width="860"></p>

Everything runs on your machine, beside the chat model, which does not change: what you said reaches it as a typed message
does. Off, the default, the voice runs nothing.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="img/voice/how-dark.png"><img src="img/voice/how-light.png" alt="How the voice works: in the browser, the microphone and the loudspeaker; on the machine that runs Lapilli, whose voice it is, whether you have finished, the ear, your model, the voice; 0.7 s from your last word to its first sound" width="860"></picture></p>

| Part | What it is | Where it runs |
|---|---|---|
| The ear | Cohere Transcribe 2.0 (Apache 2.0) | the large one on a V100 the chat model does not use, else the small one on the processor |
| The voice | 27 voices of Pocket TTS (MIT; each voice has its license) | the processor |
| | or 9 voices of Qwen3-TTS (Apache 2.0) | a V100 the chat model does not use |
| The end of a sentence | Silero VAD and Smart Turn for how the voice sounds, the words themselves for the rest | the processor |
| Who it listens to | VoxLock and CAM++ (Apache 2.0): one voice, picked out of the others | the processor |

- **It starts to answer 0.7 s after your last word**, with Qwen3.6-35B-A3B on one V100, the ear on the other and the voice on
  the processor: six questions, from the end of the sentence to the first sound of the answer, 0.70 to 0.78 s, and 1.4 s for
  one that sounded unfinished.
- **The chat model keeps its speed**: that model writes a conversation at 277 tokens/s without the voice, and at 277 with an
  ear, a voice and the filter below all working without a pause on the processor. The Flash-Next, which computes experts on
  the processor too, goes from 97 to 95 beside the filter alone, and to 94 beside the three. On the model's own card an ear and
  a voice would take half of its speed, so the server never puts them there by itself.
- **It listens to you, not to the television.** A microphone hears the whole room: with a French television on, 12 dB under the
  person, 116 of its words were written down each minute, and the answer waited 8 s for it to be silent. The voice mode follows
  the voice that starts the conversation, or yours once you have recorded it in the page (a few sentences, kept on your machine).
  With a recorded voice, all 60 sentences of 12 people were heard over that television, 12% of their words wrong (2% without it),
  and no message came from the television. In a calm room the ear gets your microphone as it is.
- **It lets you think.** "I would like, um..." is not the end of a sentence: it waits. Of 846 requests people spoke to a bank,
  it never took a finished one for an unfinished one.
- **A sneeze is not a message.** Of 2,000 everyday noises, 27 ended in words; of 944 short sentences (80 by people, the others
  by synthetic voices), one was lost.
- **It does not answer itself.** Through a loudspeaker it hears its own voice come back and tells it from yours, so that you
  can interrupt it without a headset. Tried in Chrome and Firefox, in a simulated room.
- **A Wi-Fi that stalls does not end it.** The page notices within ten seconds, opens another connection by itself, goes on
  listening to the same voice, and the answer resumes at the sentence that was cut.
- **French and English**, or either one: each answer is read by the voice of its own language.
- **From a phone**: browsers give the microphone to https pages only, so the server also answers https, at the same address,
  with one switch. On an iPhone, Safari refuses a page's WebSocket when the server made its own certificate: the conversation
  then goes over plain requests, by itself.
- **For your own programs**: OpenAI's `/v1/audio/transcriptions` and `/v1/audio/speech`.

<p align="center"><img src="img/voice/install.png" alt="The Voice section of the About window: 1, its switch; 2, the licenses to accept; 3, the download; below, the language you speak" width="600">&nbsp;&nbsp;<img src="img/voice/phone.png" alt="A spoken conversation on a phone" width="167"></p>

About, **Voice**, turns it on and downloads what it needs: 1.0 GB for one language, and 2.1 GB more for the large ear. Everything
else, and what each part was measured at: [docs/voice.md](voice.md).
