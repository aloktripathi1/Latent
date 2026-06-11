import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Latent — ML Algorithm Visualizer",
  description: "Interactive visualizations of ML/DL algorithms, step by step.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="h-full">
      <body className="h-full">{children}</body>
    </html>
  );
}
