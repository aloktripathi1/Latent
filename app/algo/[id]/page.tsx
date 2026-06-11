import { notFound } from "next/navigation";
import { getAlgo } from "@/algorithms/registry";
import AlgoViewerLoader from "@/components/AlgoViewerLoader";

interface Props {
  params: Promise<{ id: string }>;
}

export default async function AlgoPage({ params }: Props) {
  const { id } = await params;
  // Validate the id server-side
  const algo = getAlgo(id);
  if (!algo) notFound();

  // Pass only the serializable id; the client resolves the module
  return <AlgoViewerLoader algoId={id} />;
}

export async function generateStaticParams() {
  const REGISTRY = (await import("@/algorithms/registry")).default;
  return REGISTRY.map((a) => ({ id: a.meta.id }));
}
