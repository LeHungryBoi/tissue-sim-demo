import AppCore from './AppCore';
import { RunnerViewport3D } from './components/RunnerViewport3D';

export default function RunnerApp() {
  return <AppCore Viewport={RunnerViewport3D} />;
}
