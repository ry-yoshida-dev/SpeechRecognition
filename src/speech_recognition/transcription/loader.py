from model_downloader import ModelDownloader

from .settings import SpeechTranscriberSettings
from .transcriber import SpeechTranscriber


class SpeechTranscriberLoader:
    """
    Loads the transcriber of its settings.
    """

    @staticmethod
    def load(settings: SpeechTranscriberSettings, model_downloader: ModelDownloader | None = None) -> SpeechTranscriber:
        """
        Load a transcriber, checking the settings and the intended use before anything is downloaded.

        Parameters
        ----------
        settings : SpeechTranscriberSettings
            Backend, weights and how the transcriber runs.
        model_downloader : ModelDownloader | None
            Downloader with its Hub settings and use policy; None takes ``ModelDownloader()``.

        Returns
        -------
        SpeechTranscriber
            Loaded transcriber.

        Raises
        ------
        license_kit.UseRestrictionError
            If the license of the weights does not permit the intended use.
        TypeError
            If a parameter has a value of another type.
        ValueError
            If a parameter is unknown or invalid, or the weights belong to another model.
        OSError
            If the weights cannot be found.
        """
        return settings.backend.transcriber_class.load(
            settings, ModelDownloader() if model_downloader is None else model_downloader
        )
